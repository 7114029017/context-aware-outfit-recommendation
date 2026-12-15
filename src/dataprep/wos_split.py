#!/usr/bin/env python3
"""Weather / occasion / style split of the context-aware descriptions and the ablation sentences
(data-preparation step 6).

Qwen3-VL-32B-Instruct splits each description into the fragments that name the weather, the occasion and the style
(exact substrings of the description, in order). The program checks and repairs the answer and then removes each
factor's fragments from the description, which gives the three ablation sentences no_weather, no_occasion and no_style.

The model gets the system prompt configs/prompts/wos_split/system.txt and the user message 'Title: "<description>"';
after a failed attempt the message also holds the problems found and hints, and the attempt is repeated (up to 4
attempts per description, each a new two-message prompt). The call applies the chat template as text and the processor
without images; decoding is greedy (do_sample=False, temperature 0, max_new_tokens 256). An answer is kept when its
first JSON object, after an automatic repair (letter case, style phrases split into exact substrings, overlapping spans
dropped), passes the validation (exact substrings, order, no overlap; a too generic occasion removed; a season named in
the description added to the weather) and no ablation sentence ends in a dangling connector. The ablation removes the
spans greedily from left to right and cleans up the punctuation and connectors left behind; the minus sign of a
negative leading temperature ("-6.7° C, ...") is kept.

Descriptions still invalid after the first pass get --rounds more passes over the invalid ones, each asking from
scratch (--retry-from-last-error starts them from the last error message instead; with greedy decoding a fresh start
can repeat the same answer). Each pass appends to its own file and continues from it when started again.

Writes to --out-dir (e.g. <data-dir>/wos):
  wos_split_results.jsonl                        one record per description: index, id, title, fragments,
                                                 title_ablation, attempts, valid, errors (and retry_meta)
  new_polyvore_outfit_titles_with_ablation.json  {id: {title, no_weather, no_occasion, no_style}} of the valid records
  wos_pass1.jsonl, wos_pass<k>_retry.jsonl       the passes
  wos_raw_responses.jsonl                        every model call
  manifest_wos_split.json

Usage (the formal run reads a frozen data folder; --limit, --ids or --allow-unfrozen for tests):
    python src/dataprep/wos_split.py --descriptions DATA/describe/new_polyvore_outfit_titles.json --out-dir DATA/wos
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/
from dataprep import shared as dp  # noqa: E402
from common import paths  # noqa: E402
from common.cli import stop  # noqa: E402
from common.io import append_jsonl, read_jsonl, sha256, write_json  # noqa: E402

STEP = Path(__file__).stem  # the program's name in its stop messages

QWEN = paths.model("qwen")  # the model and its pinned revision (configs/models.tsv)
SYSTEM_PROMPT = (dp.PROMPTS / "wos_split" / "system.txt").read_text(encoding="utf-8")
PROGRAM_VERSION = "v5"  # the version of the factor-split program, recorded in the logs and the manifest

RETRY_EXTRACTION = 4
MAX_NEW_TOKENS = 256
DO_SAMPLE = False
TEMPERATURE = 0.0

SEASON_WORDS = ["summer", "winter", "spring", "fall", "autumn"]

OCC_PREP_PREFIXES = ("for ", "to ", "during ", "on ", "at ", "in ")
GENERIC_OCC = {"Day", "Days"}
CONNECTOR_ONLY = {"&", "and", "or"}

_WORD_STOPWORDS = {
    "a", "an", "the", "and", "or", "for", "with", "to", "during", "on", "at", "in"
}

# =========================
# Helpers
# =========================
def _first_param_device(model):
    return next(model.parameters()).device


def _dedupe_preserve_order(xs: List[str]) -> List[str]:
    seen = set()
    out = []
    for x in xs:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def _find_season_matches_verbatim(title: str) -> List[str]:
    pattern = r"\b(" + "|".join(map(re.escape, SEASON_WORDS)) + r")\b"
    matches = []
    for m in re.finditer(pattern, title, flags=re.IGNORECASE):
        matches.append(title[m.start():m.end()])
    return _dedupe_preserve_order(matches)


def _greedy_spans_forward(title: str, frags: List[str]) -> Optional[List[Tuple[int, int]]]:
    spans: List[Tuple[int, int]] = []
    cursor = 0
    for frag in frags:
        idx = title.find(frag, cursor)
        if idx == -1:
            return None
        spans.append((idx, idx + len(frag)))
        cursor = idx + len(frag)
    return spans


# =========================
# Ablation: removing the fragments and cleaning up what is left
# =========================
def cleanup_ablation_v5(s: str) -> str:
    """Remove the punctuation, connectors and prepositions left over after the fragments were cut out.
    An empty result is allowed."""
    s = re.sub(r"\s+", " ", s).strip()
    if s == "":
        return ""

    # ": for" -> " for"
    s = re.sub(r":\s+(for|with|to|during|on|at|in)\b", r" \1", s, flags=re.IGNORECASE)

    # ": A", "– A"
    s = re.sub(r"[:：]\s+(a|an|the)\b", r" \1", s, flags=re.IGNORECASE)
    s = re.sub(r"[–—-]\s+(a|an|the)\b", r" \1", s, flags=re.IGNORECASE)

    # orphan punctuation at both ends
    s = re.sub(r"^[\s,;:\-–—&]+", "", s).strip()
    s = re.sub(r"[\s,;:\-–—&]+$", "", s).strip()

    # prepositions (their object stays)
    s = re.sub(r"\b(for|with|to|during|on|at|in)\s+(a|an|the)\s+", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\b(for|with|to|during|on|at|in)\s+", "", s, flags=re.IGNORECASE)

    # "for with" artifact
    s = re.sub(r"\b(for)\s+(with|to|during|on|at|in)\b", r"\2", s, flags=re.IGNORECASE)

    # ": & X" / "– & X"
    s = re.sub(r"[:：]\s*&\s*", "", s)
    s = re.sub(r"[–—-]\s*&\s*", "", s)

    # spaces around punctuation
    s = re.sub(r"\s+([,;:])", r"\1", s)
    s = re.sub(r",\s*", ", ", s)
    s = re.sub(r"\s+", " ", s).strip()

    # trailing punctuation, once before the stubs
    s = re.sub(r"[\s,;:\-–—&]+$", "", s).strip()

    # orphan stubs at the end
    s = re.sub(r"\b(a|an|the)\s*$", "", s, flags=re.IGNORECASE).strip()
    s = re.sub(r"\b(and|or)\s*$", "", s, flags=re.IGNORECASE).strip()
    s = re.sub(r"\b(for|with|to|during|on|at|in)\s*$", "", s, flags=re.IGNORECASE).strip()

    # orphan stubs at the start
    s = re.sub(r"^(a|an|the)\b\s+", "", s, flags=re.IGNORECASE).strip()
    s = re.sub(r"^(and|or)\b\s+", "", s, flags=re.IGNORECASE).strip()

    # --- Final final stub cleanup (fix remaining trailing 'A'/'a' after punctuation cleanup) ---
    s = re.sub(r"\s+", " ", s).strip()

    # remove trailing orphan articles/connectors/prepositions AGAIN
    s = re.sub(r"\b(a|an|the)\s*$", "", s, flags=re.IGNORECASE).strip()
    s = re.sub(r"\b(and|or)\s*$", "", s, flags=re.IGNORECASE).strip()
    s = re.sub(r"\b(for|with|to|during|on|at|in)\s*$", "", s, flags=re.IGNORECASE).strip()

    # remove leading orphan articles/connectors AGAIN (rare but harmless)
    s = re.sub(r"^(a|an|the)\b\s+", "", s, flags=re.IGNORECASE).strip()
    s = re.sub(r"^(and|or)\b\s+", "", s, flags=re.IGNORECASE).strip()

    # final punctuation cleanup again
    s = re.sub(r"[\s,;:\-–—&]+$", "", s).strip()
    s = re.sub(r"^[\s,;:\-–—&]+", "", s).strip()

    if re.fullmatch(r"[,;:\-–—&\s]*", s or ""):
        return ""

    return s


_LEADING_MINUS = re.compile(r"\s*-(?=\d)")


def keep_minus(cleanup):
    """The cleanup strips a leading '-', also the sign of '-6.7° C, ...'; put the sign back."""
    def cleanup_keeping_minus(s: str) -> str:
        out = cleanup(s)
        if _LEADING_MINUS.match(s) and out[:1].isdigit():
            return "-" + out
        return out
    return cleanup_keeping_minus


# the cleanup ablate() applies
cleanup_ablation = keep_minus(cleanup_ablation_v5)


def ablation_is_broken(s: str) -> bool:
    s = s.strip()
    if s == "":
        return False

    if re.search(r"(&|:|,)\s*$", s):
        return True

    if re.search(r"\b(and|or|a|an|the|for|with|to|during|on|at|in)\s*$", s, flags=re.IGNORECASE):
        return True

    if re.search(r":\s*&", s):
        return True

    return False


def ablate(title: str, frags: List[str]) -> str:
    spans = _greedy_spans_forward(title, frags) or []
    out = []
    cur = 0
    for a, b in spans:
        out.append(title[cur:a])
        cur = b
    out.append(title[cur:])
    return cleanup_ablation("".join(out))


# =========================
# Automatic repair of the answer before the validation
# =========================
def _case_insensitive_unique_match(title: str, span: str) -> Optional[str]:
    if span in title:
        return span
    matches = list(re.finditer(re.escape(span), title, flags=re.IGNORECASE))
    if len(matches) == 1:
        m = matches[0]
        return title[m.start():m.end()]
    return None


def _tokenize_phrase_for_split(phrase: str) -> List[str]:
    return [t for t in phrase.strip().split() if t]


def _recover_style_phrase_by_chunks(title: str, phrase: str) -> List[str]:
    """Split a style phrase that is not a substring of the title into chunks that are, cautiously:
    'relaxed vibe' -> ['relaxed', 'vibe'] when the title has another word in between."""
    tokens = _tokenize_phrase_for_split(phrase)
    if not tokens:
        return []

    out: List[str] = []
    i = 0
    while i < len(tokens):
        best = None
        best_j = None

        # longest chunk first
        for j in range(len(tokens), i, -1):
            cand = " ".join(tokens[i:j])

            if all(tok.lower() in _WORD_STOPWORDS for tok in cand.split()):
                continue

            if cand in title:
                best = cand
                best_j = j
                break

            ci = _case_insensitive_unique_match(title, cand)
            if ci is not None:
                best = ci
                best_j = j
                break

        if best is not None:
            out.append(best)
            i = best_j
        else:
            tok = tokens[i]
            if tok.lower() not in _WORD_STOPWORDS:
                if tok in title:
                    out.append(tok)
                else:
                    ci = _case_insensitive_unique_match(title, tok)
                    if ci is not None:
                        out.append(ci)
            i += 1

    return _dedupe_preserve_order(out)


def _prune_overlaps_keep_order(title: str, spans: List[str]) -> List[str]:
    """The spans in their order, without those that a forward scan without overlaps cannot place (typically a
    small overlapping fragment such as Vibes / Look / Ensemble)."""
    kept: List[str] = []
    cursor = 0
    for s in spans:
        idx = title.find(s, cursor)
        if idx != -1:
            kept.append(s)
            cursor = idx + len(s)
        else:
            continue  # overlaps an earlier span or is out of order
    return kept


def auto_repair_model_output(obj: Any, title: str) -> Any:
    """Deterministic repair before the validation: 1) the title's letter case, 2) style phrases that are not
    substrings split into chunks, 3) overlapping spans of one factor dropped."""
    if not isinstance(obj, dict):
        return obj

    repaired: Dict[str, Any] = {}
    for k in ("weather", "occasion", "style"):
        v = obj.get(k, [])
        if not isinstance(v, list):
            repaired[k] = v
            continue

        new_items: List[str] = []
        for x in v:
            if not isinstance(x, str) or x == "":
                continue

            if x in title:
                new_items.append(x)
                continue

            # case-only fix
            ci = _case_insensitive_unique_match(title, x)
            if ci is not None:
                new_items.append(ci)
                continue

            # style-specific split repair
            if k == "style":
                chunks = _recover_style_phrase_by_chunks(title, x)
                if chunks:
                    new_items.extend(chunks)
                    continue

            # occasions are not split (Relaxed Day must not become Relaxed / Day)
            new_items.append(x)

        new_items = _dedupe_preserve_order(new_items)
        new_items = _prune_overlaps_keep_order(title, new_items)
        repaired[k] = new_items

    # preserve extra keys
    for k, v in obj.items():
        if k not in repaired:
            repaired[k] = v
    return repaired


# =========================
# Validation and repair
# =========================
def _basic_validate(obj: Any, title: str) -> Tuple[bool, Optional[Dict[str, List[str]]], List[str]]:
    errors: List[str] = []
    if not isinstance(obj, dict):
        return False, None, ["output is not a JSON object"]

    for k in ("weather", "occasion", "style"):
        if k not in obj:
            errors.append(f"missing key: {k}")
    if errors:
        return False, None, errors

    cleaned: Dict[str, List[str]] = {}
    for k in ("weather", "occasion", "style"):
        v = obj.get(k)
        if not isinstance(v, list):
            errors.append(f"{k} is not a list")
            continue

        items = [x for x in v if isinstance(x, str) and x != ""]
        items = _dedupe_preserve_order(items)

        for frag in items:
            if frag.strip().lower() in CONNECTOR_ONLY:
                errors.append(f"illegal connector-only span in {k}: {frag!r}")

        cursor = 0
        for frag in items:
            if frag not in title:
                errors.append(f"not a substring of title in {k}: {frag!r}")
                continue
            idx = title.find(frag, cursor)
            if idx == -1:
                errors.append(f"order/overlap violated in {k}: {frag!r}")
                continue
            cursor = idx + len(frag)

        cleaned[k] = items

    return (len(errors) == 0), (cleaned if len(errors) == 0 else None), errors


def _repair_occasion(cleaned: Dict[str, List[str]]) -> Dict[str, List[str]]:
    weather_spans = cleaned.get("weather", [])
    occ = cleaned.get("occasion", [])
    repaired = []

    for o in occ:
        o_strip = o.lstrip()
        o_low = o_strip.lower()

        if o_strip in GENERIC_OCC:
            continue
        if o_low.startswith(OCC_PREP_PREFIXES):
            continue

        contained = False
        for w in weather_spans:
            if o != w and o in w:
                contained = True
                break
        if contained:
            continue

        repaired.append(o)

    cleaned["occasion"] = _dedupe_preserve_order(repaired)
    return cleaned


def _season_covered_by_weather(title: str, weather: List[str]) -> List[str]:
    seasons = _find_season_matches_verbatim(title)
    w_low = [x.lower() for x in weather]
    missing = []
    for s in seasons:
        s_low = s.lower()
        if not any(s_low in w for w in w_low):
            missing.append(s)
    return missing


def _insert_missing_seasons_into_weather(title: str, weather: List[str], missing: List[str]) -> List[str]:
    """Add a season named in the title but not covered by the weather fragments to the weather, so that the
    attempt does not fail on it again and again."""
    if not missing:
        return weather

    positions: List[Tuple[int, int, str]] = []
    cursor = 0
    for w in weather:
        idx = title.find(w, cursor)
        if idx == -1:
            idx = title.find(w)
        if idx == -1:
            continue
        positions.append((idx, idx + len(w), w))
        cursor = idx + len(w)

    season_pos: List[Tuple[int, int, str]] = []
    for s in missing:
        idx = title.lower().find(s.lower())
        if idx != -1:
            season_pos.append((idx, idx + len(s), s))

    merged = positions + season_pos
    merged.sort(key=lambda x: (x[0], -(x[1] - x[0])))

    new_weather: List[str] = []
    last_end = -1
    seen = set()
    for a, b, span in merged:
        if span in seen:
            continue
        if a < 0:
            continue
        if a < last_end:
            continue
        if span not in title:
            continue
        new_weather.append(span)
        seen.add(span)
        last_end = b

    return new_weather


def validate_repair_and_finalize(obj: Any, title: str) -> Tuple[bool, Optional[Dict[str, List[str]]], List[str]]:
    ok, cleaned, errs = _basic_validate(obj, title)
    if not ok or cleaned is None:
        return False, None, errs

    cleaned = _repair_occasion(cleaned)

    missing_seasons = _season_covered_by_weather(title, cleaned.get("weather", []))
    if missing_seasons:
        cleaned["weather"] = _insert_missing_seasons_into_weather(title, cleaned.get("weather", []), missing_seasons)

    missing_seasons2 = _season_covered_by_weather(title, cleaned.get("weather", []))
    if missing_seasons2:
        return False, None, [f"season not covered by weather: {ms!r}" for ms in missing_seasons2]

    return True, cleaned, []


# =========================
# The model call
# =========================
def user_text_for(title: str, feedback: Optional[str]) -> str:
    """The user message: the description, and after a failed attempt the problems found with hints."""
    user_text = f'Title: "{title}"'
    if feedback:
        extra_hints = []

        if ("occasion too generic" in feedback) or ("contained in weather" in feedback):
            extra_hints.append("Hint: If no standalone occasion exists, set occasion to [] (empty list).")

        if ("not a substring of title" in feedback) or ("order/overlap violated" in feedback):
            extra_hints.append(
                "Hint: Every span must be an EXACT contiguous substring from the title. "
                "Do NOT combine non-adjacent words. "
                "If you need both ends of a phrase separated by other words, output them as separate spans "
                "(for example, 'Effortless' and 'Vibes' as two spans, not a merged phrase)."
            )
            extra_hints.append(
                "Hint: Phrases like 'relaxed vibe' or 'polished look' often fail if another word is in between in the "
                "title. In that case, split them into separate spans that actually exist in the title."
            )

        if "no_style broken" in feedback:
            extra_hints.append(
                "Hint: To avoid dangling ':' or '&' or articles like 'A', include nearby punctuation/connectors "
                "inside a style span when needed (still must be exact substring), especially in patterns like "
                "'X: A & B ...'."
            )

        hint_block = ("\n" + "\n".join(extra_hints)) if extra_hints else ""

        user_text += (
            "\n\nIssues:\n" + feedback +
            hint_block +
            "\nReturn corrected JSON only."
        )
    return user_text


def llm_extract(model, processor, title: str, feedback: Optional[str] = None) -> str:
    import torch
    user_text = user_text_for(title, feedback)
    messages = [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {"role": "user", "content": [{"type": "text", "text": user_text}]},
    ]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    inputs = processor(text=[prompt], images=None, return_tensors="pt")
    inputs = {k: v.to(_first_param_device(model)) for k, v in inputs.items()}

    with torch.no_grad():
        generated = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=DO_SAMPLE,
            temperature=TEMPERATURE,
        )

    in_len = inputs["input_ids"].shape[1]
    out_text = processor.batch_decode(generated[:, in_len:], skip_special_tokens=True)[0]
    return out_text.strip()


# =========================
# Loading and merging
# =========================
def load_titles(json_path: str) -> List[Dict[str, Any]]:
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    records: List[Dict[str, Any]] = []
    if isinstance(data, dict):
        for outfit_id, item in data.items():
            if isinstance(item, dict) and isinstance(item.get("title"), str):
                t = item["title"].strip()
                if t:
                    records.append({"id": str(outfit_id), "title": t})
        return records

    if isinstance(data, list):
        for x in data:
            if isinstance(x, dict) and isinstance(x.get("title"), str):
                t = x["title"].strip()
                if t:
                    records.append({"title": t})
            elif isinstance(x, str) and x.strip():
                records.append({"title": x.strip()})
        return records

    raise ValueError("Unsupported JSON format.")


def is_valid_row(r: Dict[str, Any]) -> bool:
    return (r.get("valid") is True) and isinstance(r.get("fragments"), dict)


def merge_retry_into_old(old_rows: List[Dict[str, Any]],
                         retry_rows: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], int, int]:
    retry_map = {}
    for r in retry_rows:
        key = ("id", str(r["id"])) if r.get("id") is not None else ("index", r.get("index"))
        retry_map[key] = r

    merged = []
    replaced = 0
    improved = 0
    for r in old_rows:
        key = ("id", str(r["id"])) if r.get("id") is not None else ("index", r.get("index"))
        if key in retry_map:
            new_r = retry_map[key]
            merged.append(new_r)
            replaced += 1
            if (not is_valid_row(r)) and is_valid_row(new_r):
                improved += 1
        else:
            merged.append(r)

    return merged, replaced, improved


def write_with_ablation(input_jsonl: Path, output_json: Path) -> int:
    """The valid records as {id: {title, no_weather, no_occasion, no_style}}, indent 2."""
    result = {}
    with input_jsonl.open("r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"[WARN] line {line_num}: JSON cannot be read: {e}")
                continue
            if obj.get("valid") is not True:
                continue
            outfit_id = str(obj.get("id", "")).strip()
            if not outfit_id:
                print(f"[WARN] line {line_num} has no id; skipped")
                continue
            title = obj.get("title", "")
            ablation = obj.get("title_ablation", {}) or {}
            result[outfit_id] = {
                "title": title,
                "no_weather": ablation.get("no_weather", ""),
                "no_occasion": ablation.get("no_occasion", ""),
                "no_style": ablation.get("no_style", "")
            }
    write_json(output_json, result, indent=2, end="")
    return len(result)


# =========================
# One description: up to RETRY_EXTRACTION attempts
# =========================
def split_one(backend, rec: Dict[str, Any], raw_log: Path, stage: str,
              first_feedback: Optional[str] = None) -> Dict[str, Any]:
    title = rec["title"]
    result: Dict[str, Any] = {"index": rec.get("index"), "id": rec.get("id"), "title": title, "fragments": None,
                              "title_ablation": None, "attempts": 0, "valid": False, "errors": []}
    if "retry_meta" in rec:
        result["retry_meta"] = rec["retry_meta"]

    feedback = first_feedback
    final_obj: Optional[Dict[str, List[str]]] = None
    final_ablation: Optional[Dict[str, str]] = None

    for attempt in range(1, RETRY_EXTRACTION + 1):
        result["attempts"] = attempt
        t0 = time.time()
        raw = backend.extract(rec, feedback)
        append_jsonl(raw_log, {"stage": stage, "id": rec.get("id"), "attempt": attempt, "version": PROGRAM_VERSION,
                                  "feedback": feedback, "response": raw, "seconds": round(time.time() - t0, 2)})

        json_str = dp.first_json_object(raw)
        if json_str is None:
            feedback = "No JSON object found. Output ONLY the JSON object."
            continue

        try:
            obj = json.loads(json_str)
        except Exception as e:
            feedback = f"JSON parse error: {e}"
            continue

        obj = auto_repair_model_output(obj, title)

        ok, cleaned, errs = validate_repair_and_finalize(obj, title)
        if not (ok and cleaned is not None):
            feedback = " ; ".join(errs) if errs else "Validation failed."
            continue

        no_weather = ablate(title, cleaned["weather"])
        no_occasion = ablate(title, cleaned["occasion"])
        no_style = ablate(title, cleaned["style"])

        broken_style = ablation_is_broken(no_style)
        broken_occ = ablation_is_broken(no_occasion)

        if broken_style or broken_occ:
            issues = []
            if broken_style:
                issues.append(f'no_style broken: "{no_style}"')
            if broken_occ:
                issues.append(f'no_occasion broken: "{no_occasion}"')
            issues.append("Adjust spans (you may include nearby spaces/punctuation) to avoid dangling artifacts.")
            feedback = " | ".join(issues)
            continue

        final_obj = cleaned
        final_ablation = {"no_weather": no_weather, "no_occasion": no_occasion, "no_style": no_style}
        break

    if final_obj is None:
        result["errors"].append(feedback or "Failed to get valid extraction.")
        return result
    result["fragments"] = final_obj
    result["title_ablation"] = final_ablation
    result["valid"] = True
    return result


# =========================
# The model
# =========================
class HFBackend:
    def __init__(self, model_dir: Path):
        import importlib.util
        if importlib.util.find_spec("accelerate") is None:  # transformers needs it for device_map
            stop(STEP, "the package accelerate is not installed; loading the model with device_map needs it: "
                       "pip install accelerate==1.11.0 (environment/requirements.txt)")
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
        import torch
        use_cuda = torch.cuda.is_available()
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            str(model_dir), device_map="auto" if use_cuda else "cpu", dtype="auto", local_files_only=True).eval()
        self.processor = AutoProcessor.from_pretrained(str(model_dir), local_files_only=True)

    def extract(self, rec, feedback):
        return llm_extract(self.model, self.processor, rec["title"], feedback=feedback)


# =========================
# Passes
# =========================
def run_pass(backend, records: List[Dict[str, Any]], out_path: Path, raw_log: Path, stage: str,
             first_feedback: Optional[Dict[str, str]] = None) -> List[Dict[str, Any]]:
    """Split every record, appending to out_path; records already in out_path are kept, so a pass continues."""
    done = {str(r["id"]): r for r in read_jsonl(out_path, missing=[], partial=True)}
    todo = [r for r in records if str(r["id"]) not in done]
    print(f"[{stage}] version {PROGRAM_VERSION}: {len(records)} descriptions, {len(done)} already done, {len(todo)} to "
          f"split")
    t0 = time.time()
    for n, rec in enumerate(todo, 1):
        res = split_one(backend, rec, raw_log, stage, (first_feedback or {}).get(str(rec["id"])))
        append_jsonl(out_path, res)
        done[str(rec["id"])] = res
        if n % 500 == 0:
            rate = (time.time() - t0) / n
            print(f"[{stage}] {n}/{len(todo)}  {rate:.2f} s/description  invalid so far "
                  f"{sum(not is_valid_row(r) for r in done.values())}")
    return [done[str(r["id"])] for r in records]


def retry_records(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The invalid rows, in index order, with retry_meta (the old attempts and errors)."""
    out = []
    for r in rows:
        if is_valid_row(r):
            continue
        out.append({"index": r.get("index"), "id": r.get("id"), "title": r["title"],
                    "retry_meta": {"old_attempts": r.get("attempts"), "old_errors": r.get("errors", [])}})
    out.sort(key=lambda x: (x.get("index") is None, x.get("index", 10**18)))
    return out


def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--descriptions", type=Path,
                    help="descriptions of a data-preparation run, e.g. "
                         "<data-dir>/describe/new_polyvore_outfit_titles.json (required)")
    ap.add_argument("--out-dir", type=Path, help="output folder, e.g. <data-dir>/wos (required)")
    ap.add_argument("--model-dir",
                    help="Qwen3-VL-32B-Instruct folder (default .local/qwen3_vl_32b_root.txt or $QWEN3_VL_32B_DIR)")
    ap.add_argument("--rounds", type=int, default=2, help="extra passes over the invalid descriptions")
    ap.add_argument("--retry-from-last-error", action="store_true",
                    help="start the extra passes from the last error message instead of from scratch")
    ap.add_argument("--limit", type=int, help="pilot: fixed random sample of this many descriptions (seed --seed)")
    ap.add_argument("--ids", help="file with one set_id per line")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--allow-unfrozen", action="store_true",
                    help="run without a data freeze (tests; not the formal run)")
    args = ap.parse_args()
    dp.require_options(ap, args, "descriptions", "out_dir")

    if not args.descriptions.is_file():
        stop(STEP, f"descriptions not found: {args.descriptions} (data-preparation step 5)")
    if not (args.limit or args.ids):  # the formal split reads a frozen data folder
        dp.require_frozen(args.descriptions.resolve().parent.parent, "factor split (wos_split.py)", args.allow_unfrozen)
    records = load_titles(str(args.descriptions))
    for i, r in enumerate(records):
        r["index"] = i
    if args.limit or args.ids:
        keep = {str(r["set_id"])
                for r in dp.select_records([{"set_id": r["id"]} for r in records], args.limit, args.ids, args.seed)}
        records = [r for r in records if r["id"] in keep]
    print(f"[INFO] {len(records)} descriptions from {args.descriptions}")

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_log = out_dir / "wos_raw_responses.jsonl"
    model_dir = dp.model_dir(QWEN["local_file"], "QWEN3_VL_32B_DIR", args.model_dir)
    backend = HFBackend(model_dir)
    model_info = {"backend": "hf", "model_id": QWEN["repository"], "expected_revision": QWEN["revision"],
                  "model_dir": str(model_dir), "downloaded_revision": paths.downloaded_revision(model_dir)}

    stages = []
    rows = run_pass(backend, records, out_dir / "wos_pass1.jsonl", raw_log, "pass1")
    stages.append({"stage": "pass1", "version": PROGRAM_VERSION, "invalid": sum(not is_valid_row(r) for r in rows)})
    for k in range(2, args.rounds + 2):
        retry = retry_records(rows)
        if not retry:
            break
        feedback = ({str(r["id"]): (r["retry_meta"]["old_errors"] or [None])[-1] for r in retry}
                    if args.retry_from_last_error else None)
        retry_rows = run_pass(backend, retry, out_dir / f"wos_pass{k}_retry.jsonl", raw_log, f"pass{k}", feedback)
        rows, replaced, improved = merge_retry_into_old(rows, retry_rows)
        stages.append({"stage": f"pass{k}", "version": PROGRAM_VERSION, "retried": len(retry), "improved": improved,
                       "invalid": sum(not is_valid_row(r) for r in rows)})
    for s in stages:
        print(f"[STAGE] {s}")

    final = out_dir / paths.WOS_FILE
    write_jsonl(final, rows)
    with_ablation = out_dir / paths.ABLATION_FILE
    n_ablation = write_with_ablation(final, with_ablation)
    invalid = [str(r.get("id")) for r in rows if not is_valid_row(r)]
    missing = {"weather": 0, "occasion": 0, "style": 0}
    for r in rows:
        if is_valid_row(r):
            for k in missing:
                missing[k] += not r["fragments"].get(k)
    dp.write_manifest(out_dir, "wos_split", vars(args), {
        "model": model_info,
        "generation": {"do_sample": DO_SAMPLE, "temperature": TEMPERATURE, "max_new_tokens": MAX_NEW_TOKENS,
                       "attempts_per_description": RETRY_EXTRACTION},
        "minus_sign": "kept",
        "inputs": {"descriptions": str(args.descriptions), "descriptions_sha256": sha256(args.descriptions),
                   "system_prompt_sha256": sha256(dp.PROMPTS / "wos_split" / "system.txt")},
        "stages": stages,
        "counts": {"descriptions": len(records), "valid": len(rows) - len(invalid), "invalid": len(invalid),
                   "empty_factor_among_valid": missing, "with_ablation": n_ablation},
        "invalid_ids": invalid,
        "outputs": {"results": str(final), "results_sha256": sha256(final),
                    "with_ablation": str(with_ablation), "with_ablation_sha256": sha256(with_ablation)},
    })
    print(f"[DONE] {len(rows)} descriptions: valid {len(rows) - len(invalid)}, invalid {len(invalid)}; "
          f"empty factor among valid {missing} -> {final}")
    if invalid:
        print(f"[WARN] still invalid (no ablation sentences, so no context features for them): {invalid[:20]}")
        # each pass continues from its own file, so the same command only reads the finished passes again
        print(f"[HINT] the finished passes are kept; run the same command with --rounds {args.rounds + 1} to ask "
              "these descriptions once more")
    return 0 if not invalid else 1

if __name__ == "__main__":
    sys.exit(main())
