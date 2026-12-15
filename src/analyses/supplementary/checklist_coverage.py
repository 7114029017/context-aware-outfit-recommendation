#!/usr/bin/env python3
"""Concept coverage between the two judges' weighted checklists C* of a data folder (thesis Figure 4-2).

The items of the Gemma checklist C*_A and of the Qwen checklist C*_B are embedded with the text model
nomic-ai/nomic-embed-text-v2-moe (prompt "passage", normalized), every A item is matched to its most similar B item and
vice versa, and the weighted share of items whose best match reaches a similarity threshold tau gives Cov A->B,
Cov B->A and their F1 for tau = 0.50 to 1.00. The category-level JSD and L1 distance of the two checklists' weights are
also computed.

The model's sentence-transformers configuration is run with transformers, on the CPU (mean pooling over all tokens
including the prompt, L2 normalization); the model code (nomic-ai/nomic-bert-2048) and the weights are loaded as
sentence-transformers loads them, with the same key remapping and strict loading, at pinned revisions downloaded by
`bash scripts/download.sh --with-nomic` (about 1.9 GB). Without them, or without the checklists C* of the data folder
(TORS_DATA_DIR; judge_paths.py), the script reports SKIPPED and writes nothing.

Writes under --out-dir: coverage_vs_tau.csv, best_matches.csv, category_distribution.csv,
figures/figure_4_2_checklist_coverage.svg and summary.md.

Usage:
    python src/analyses/supplementary/checklist_coverage.py --run-root RUN [--analyses-dir DIR | --out-dir DIR]
"""
from __future__ import annotations

import argparse
import importlib
import sys
import types
from pathlib import Path

import numpy as np
from scipy.spatial.distance import jensenshannon

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # src/
from analyses.svg import PALETTE, line_chart
from common import judge_paths
from common import run_layout
from common import paths
from common.cli import stop
from common.io import read_json, sha256, write_csv, write_lines

STEP = Path(__file__).stem  # the program's name in its stop messages

MODEL_REVISION = paths.model("nomic")["revision"]  # nomic-ai/nomic-embed-text-v2-moe (configs/models.tsv)
CODE_REVISION = paths.model("nomic_code")["revision"]  # nomic-ai/nomic-bert-2048
PINNED = {  # SHA-256 of the downloaded files
    "model.safetensors": "097012b27af76d80af74fed4bc2ccc9091245286f776adf03ad1758a24ade9a0",
    "tokenizer.json": "3a56def25aa40facc030ea8b0b87f3688e4b3c39eb8b45d5702b3a1300fe2a20",
    "modeling_hf_nomic_bert.py": "3b24a366c4cc31b869466ccfb7bbb8879e138c97f8de06c83d4fa1e31a21f149",
    "configuration_hf_nomic_bert.py": "f7871694b8de3d3df4ac6640313d5799ce323261a0fb90c5cc567ecc34a0039e",
}
PROMPT = "search_document: "  # config_sentence_transformers.json, prompt "passage"
MAX_SEQ_LENGTH = 512          # sentence_bert_config.json
TAU_FOCUS_Q = 0.90
TAUS = [float(round(x, 4)) for x in np.arange(0.5, 1.0 + 1e-12, 0.01)]
COLUMNS = ["tau", "lenA", "lenB", "Cov_A_to_B_weighted (recall-like)", "Cov_B_to_A_weighted (precision-like)",
           "F1_weighted", "Cov_A_to_B_count", "Cov_B_to_A_count", "AvgMaxSim_A_to_B", "AvgMaxSim_B_to_A"]


def checklist_items(path: Path) -> list[dict]:
    """The checklist items (id, text stripped, category, weight)."""
    return [{"id": str(i["id"]), "text": str(i["text"]).strip(), "category": str(i["category"]),
             "weight": float(i["weight"])} for i in read_json(path)["checklist"]]


class NomicEncoder:
    """SentenceTransformer("nomic-ai/nomic-embed-text-v2-moe", trust_remote_code=True).encode(...,
    prompt_name="passage", normalize_embeddings=True): Transformer -> mean Pooling (include_prompt) -> Normalize."""

    def __init__(self, model_dir: Path, code_dir: Path):
        import torch
        from safetensors.torch import load_file
        from transformers import AutoTokenizer

        sys.dont_write_bytecode = True
        package = types.ModuleType("nomic_bert_2048")
        package.__path__ = [str(code_dir)]
        sys.modules["nomic_bert_2048"] = package
        configuration = importlib.import_module("nomic_bert_2048.configuration_hf_nomic_bert")
        modeling = importlib.import_module("nomic_bert_2048.modeling_hf_nomic_bert")
        config = configuration.NomicBertConfig.from_pretrained(str(model_dir))
        # NomicBertModel.from_pretrained with a hub name, as sentence-transformers called it: remap, strict load
        model = modeling.NomicBertModel(config, add_pooling_layer=False)
        state = modeling.remap_bert_state_dict(load_file(str(model_dir / "model.safetensors")), config,
                                               remove_bert=True,
                                               remove_cls_weights=True,
                                               add_pooling_layer=getattr(config, "add_pooling_layer", False))
        model.load_state_dict(state, strict=True)
        self.model = model.eval()
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        self.torch = torch

    def encode(self, texts: list[str]) -> np.ndarray:
        torch = self.torch
        texts = [(PROMPT + t).strip() for t in texts]
        features = self.tokenizer(texts, padding=True, truncation="longest_first", return_tensors="pt",
                                  max_length=MAX_SEQ_LENGTH)
        with torch.no_grad():
            tokens = self.model(**features, return_dict=False)[0]
        mask = features["attention_mask"].unsqueeze(-1).to(tokens.dtype)
        pooled = (tokens * mask).sum(1) / torch.clamp(mask.sum(1), min=1e-9)
        return torch.nn.functional.normalize(pooled, p=2, dim=1).numpy()


def nomic_folders(args: argparse.Namespace) -> tuple[Path, Path] | None:
    """The folders of the model and of its code at the pinned revisions; None if they are not downloaded."""
    model_dir, code_dir = (paths.recorded_folder(paths.NOMIC_MODEL_RECORD, args.model_dir),
                           paths.recorded_folder(paths.NOMIC_CODE_RECORD, args.code_dir))
    if model_dir is None or code_dir is None or not (model_dir / "model.safetensors").is_file() \
            or not (code_dir / "modeling_hf_nomic_bert.py").is_file():
        return None
    for name, digest in PINNED.items():
        path = (model_dir if name in ("model.safetensors", "tokenizer.json") else code_dir) / name
        if sha256(path) != digest:
            stop(STEP, f"{path} differs from the pinned revision")
    return model_dir, code_dir


def category_weights(items: list[dict]) -> dict:
    """category -> its share of the checklist's total weight."""
    total = {}
    for i in items:
        total[i["category"]] = total.get(i["category"], 0.0) + i["weight"]
    s = sum(total.values())
    return {k: v / s for k, v in total.items()}


def write_category_distribution(A: list[dict], B: list[dict], out: Path) -> tuple[float, float]:
    """category_distribution.csv; the JSD and the L1 distance of the two checklists' category weights."""
    pA, pB = category_weights(A), category_weights(B)
    cats = sorted(set(pA) | set(pB))
    vecA = np.array([pA.get(c, 0.0) for c in cats])
    vecB = np.array([pB.get(c, 0.0) for c in cats])
    jsd = float(jensenshannon(vecA, vecB, base=2.0) ** 2)
    l1 = float(np.abs(vecA - vecB).sum())
    write_csv(out / "category_distribution.csv", ["category", "A_weight_ratio", "B_weight_ratio"],
              [[c, repr(float(a)), repr(float(b))] for c, a, b in zip(cats, vecA, vecB)])
    return jsd, l1


def write_coverage(encoder: NomicEncoder, A: list[dict], B: list[dict], out: Path) -> tuple:
    """coverage_vs_tau.csv, best_matches.csv and thesis Figure 4-2; the rows of coverage_vs_tau.csv, the weighted
    average best-match similarities A->B and B->A, the focus tau and the best-match similarities of A and of B."""
    S = encoder.encode([i["text"] for i in A]) @ encoder.encode([i["text"] for i in B]).T
    wA, wB = np.array([i["weight"] for i in A]), np.array([i["weight"] for i in B])
    maxA, maxB = S.max(axis=1), S.max(axis=0)
    bestB, bestA = S.argmax(axis=1), S.argmax(axis=0)
    avg_ab, avg_ba = float((wA * maxA).sum() / wA.sum()), float((wB * maxB).sum() / wB.sum())
    tau_focus = float(np.quantile(np.concatenate([maxA, maxB]), TAU_FOCUS_Q))
    rows = []
    for tau in TAUS:
        cov_ab = float((wA * (maxA >= tau)).sum() / wA.sum())
        cov_ba = float((wB * (maxB >= tau)).sum() / wB.sum())
        f1 = 0.0 if (cov_ba + cov_ab) == 0 else float(2 * cov_ba * cov_ab / (cov_ba + cov_ab))
        rows.append([tau, len(A), len(B), cov_ab, cov_ba, f1, float((maxA >= tau).mean()), float((maxB >= tau).mean()),
                     avg_ab, avg_ba])
    write_csv(out / "coverage_vs_tau.csv", COLUMNS, [[v if isinstance(v, int) else repr(v) for v in r] for r in rows])
    write_csv(out / "best_matches.csv", ["direction", "item", "category", "weight", "best_match", "max_similarity",
                                         f"covered_at_tau_{tau_focus:.4f}"],
              [["A->B", f"Gemma {A[i]['id']}", A[i]["category"], A[i]["weight"], f"Qwen {B[bestB[i]]['id']}",
                f"{maxA[i]:.6f}", "yes" if maxA[i] >= tau_focus else ""] for i in np.argsort(-maxA, kind="stable")]
              + [["B->A", f"Qwen {B[j]['id']}", B[j]["category"], B[j]["weight"], f"Gemma {A[bestA[j]]['id']}",
                  f"{maxB[j]:.6f}", "yes" if maxB[j] >= tau_focus else ""] for j in np.argsort(-maxB, kind="stable")])
    line_chart(out / "figures" / "figure_4_2_checklist_coverage.svg",
               "Many-to-many rubric coverage vs tau (Nomic v2, passage/passage) (thesis Figure 4-2)", TAUS,
               [{"name": "Cov A→B (weighted)", "y": [r[3] for r in rows], "color": PALETTE[0]},
                {"name": "Cov B→A (weighted)", "y": [r[4] for r in rows], "color": PALETTE[1]},
                {"name": "F1 (weighted)", "y": [r[5] for r in rows], "color": PALETTE[2]}],
               "tau (similarity threshold)", "score", legend_at="lower left",
               subtitle=f"A = Gemma checklist ({len(A)} items), B = Qwen checklist ({len(B)} items)")
    return rows, avg_ab, avg_ba, tau_focus, maxA, maxB


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    run_layout.add_analysis_options(parser)
    parser.add_argument("--model-dir", default=None,
                        help="default: the path recorded by scripts/download.sh --with-nomic")
    parser.add_argument("--code-dir", default=None,
                        help="default: the path recorded by scripts/download.sh --with-nomic")
    args = parser.parse_args()
    paths.require_data_dir("the checklist coverage check")

    folders = nomic_folders(args)
    if folders is None:
        print("[SUPPLEMENTARY] checklist coverage SKIPPED: the Nomic embedding model is not downloaded "
              "(bash scripts/download.sh --with-nomic)")
        return
    out = run_layout.analysis_out_dir(args, run_layout.SUPPLEMENTARY, Path(__file__).stem)
    checklists = judge_paths.checklist_files()
    path_a, path_b = checklists["gemma"], checklists["qwen"]
    missing = judge_paths.missing((path_a, path_b))
    if missing:
        print("[SUPPLEMENTARY] checklist coverage SKIPPED: the checklists C* of this data source are missing ("
              + ", ".join(missing) + "); run src/judge/ first")
        return

    A, B = checklist_items(path_a), checklist_items(path_b)
    jsd, l1 = write_category_distribution(A, B, out)  # category-level similarity
    # embeddings and many-to-many coverage
    rows, avg_ab, avg_ba, tau_focus, maxA, maxB = write_coverage(NomicEncoder(*folders), A, B, out)

    focus = next((r for r in rows if abs(r[0] - 0.80) < 1e-9), None)
    drop = next((r[0] for r in rows if r[5] < 1.0), None)
    f1_line = (f"At tau = 0.80: Cov A→B {focus[3]:.4f}, Cov B→A {focus[4]:.4f}, F1 {focus[5]:.4f}; the weighted F1 "
               f"first drops below 1 at tau = {drop:.2f} (the thesis: all three stay high up to 0.80)." if focus
               else "")
    lines = [
        "# Checklist coverage (thesis Figure 4-2)",
        "",
        "Computed by `src/analyses/supplementary/checklist_coverage.py` with nomic-ai/nomic-embed-text-v2-moe at "
        "revision",
        f"{MODEL_REVISION} (model code nomic-ai/nomic-bert-2048 at {CODE_REVISION}), on the CPU, from the "
        "checklists C*",
        f"of the data folder `{paths.data_dir()}`. A = Gemma checklist C* ({len(A)} items), B = Qwen "
        f"checklist C* ({len(B)} items).",
        "",
        "| Value | This run |",
        "|---|---:|",
        f"| AvgMaxSim A→B | {avg_ab:.6f} |",
        f"| AvgMaxSim B→A | {avg_ba:.6f} |",
        f"| Category JSD | {jsd:.6f} |",
        f"| Category L1 | {l1:.6f} |",
        f"| tau focus (90% quantile of the best-match similarities) | {tau_focus:.6f} |",
        f"| Uncovered at tau focus: A / B | {int((maxA < tau_focus).sum())} / {int((maxB < tau_focus).sum())} |",
        "",
        f1_line,
        "",
        "Files: `coverage_vs_tau.csv`, `best_matches.csv`, `category_distribution.csv`,",
        "`figures/figure_4_2_checklist_coverage.svg`.",
    ]
    write_lines(out / "summary.md", lines)
    print(f"[SUPPLEMENTARY] checklist coverage written to {out}")


if __name__ == "__main__":
    main()
