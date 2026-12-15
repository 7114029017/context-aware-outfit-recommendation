#!/usr/bin/env python3
"""Checks for the counterfactual pairs of manuscript Table 4 (CPU, no model; needs Polyvore, a data folder and a run).

src/analyses/extensions/counterfactual_pairs.py build_pairs draws the 24 pairs from the W/O/S annotation of the data
folder (TORS_DATA_DIR) and the run's seed-1 per-query file of the context-aware model
(<run>/extensions/main_cir_per_query/context_seed1/detail_cir_main.csv). The run is TORS_TEST_RUN, else the newest
runs/full_* folder that has that file.
1. The data folder's annotation and the run's per-query file give the run's extensions/counterfactual/pairs.csv
   byte for byte.
2. A changed annotation (the 24 outfits of those pairs made invalid, temperatures in the weather fragments of every
   second record raised by 5 °C) gives 24 pairs, four per direction, distinct outfits, a different temperature median,
   and counterfactual texts built from that annotation's ablation sentences.
3. counterfactual.py draws the pairs from the per-query file and reads them (the source code path is checked, not
   run).
Without the Polyvore download, a data folder or such a run every check is skipped.

Run: python tests/analyses/test_counterfactual_pairs.py
"""
from __future__ import annotations

import json
import os
import re
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "tests"))
from helpers import check, find_run, finish, skip  # noqa: E402

PER_QUERY = Path("extensions") / "main_cir_per_query" / "context_seed1" / "detail_cir_main.csv"


def main() -> int:
    from common import paths
    poly = paths.known_polyvore_root()
    run = find_run(lambda p: (p / PER_QUERY).is_file())
    if not os.environ.get("TORS_DATA_DIR") or poly is None \
            or not (poly / "disjoint" / "test.json").is_file() or run is None:
        skip("every check: needs TORS_DATA_DIR, the Polyvore download (scripts/download.sh) and a run with "
              "extensions/main_cir_per_query/context_seed1/detail_cir_main.csv (TORS_TEST_RUN)")
        return 0
    import pandas as pd
    from analyses.extensions import counterfactual_pairs as cpc
    detail = pd.read_csv(run / PER_QUERY, dtype=str)
    published = run / "extensions" / "counterfactual" / "pairs.csv"
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        pairs, info = cpc.build_pairs(paths.wos_split_results(), detail, poly)
        cpc.save_pairs(tmp / "a.csv", pairs)
        check(f"1. the run's pairs.csv byte for byte ({run.name})",
              published.is_file() and (tmp / "a.csv").read_bytes() == published.read_bytes(),
              f"{info['frame']:,} queries, median {info['temperature_threshold']:.2f} °C")

        changed, drawn_ids = tmp / "wos.jsonl", set(pairs["set_id"])
        temp = re.compile(r"(-?\d+(?:\.\d+)?)(\s*°\s*C)")
        with paths.wos_split_results().open(encoding="utf-8") as src, changed.open("w", encoding="utf-8") as dst:
            for n, line in enumerate(x for x in src if x.strip()):
                obj = json.loads(line)
                if str(obj.get("id")) in drawn_ids:
                    obj["valid"] = False
                w_frags = obj.get("fragments", {}).get("weather", [])
                if n % 2 == 0 and isinstance(w_frags, list):
                    obj["fragments"]["weather"] = [temp.sub(lambda m: f"{float(m.group(1)) + 5:g}{m.group(2)}", str(x))
                                                   for x in w_frags]
                dst.write(json.dumps(obj, ensure_ascii=False) + "\n")
        pairs3, info3 = cpc.build_pairs(changed, detail, poly)
        abl = {}
        for line in changed.read_text(encoding="utf-8").splitlines():
            obj = json.loads(line)
            abl[str(obj["id"])] = obj.get("title_ablation", {})
        texts_ok = all(cpc.clean_text(abl[r.set_id].get(f"no_{r.factor}", "")) in r.counterfactual_description
                       for r in pairs3.itertuples(index=False))
        per_direction = pairs3.groupby("direction").size().tolist()
        check("2. changed annotation: 24 pairs, 4 per direction, distinct outfits, own texts",
              len(pairs3) == 24 and per_direction == [4] * 6 and pairs3["set_id"].nunique() == 24 and texts_ok
              and info3["temperature_threshold"] != info["temperature_threshold"]
              and not set(pairs3["set_id"]) & drawn_ids,
              f"median {info['temperature_threshold']:.2f} -> {info3['temperature_threshold']:.2f} °C")

    src = (REPO / "src" / "analyses" / "extensions" / "counterfactual.py").read_text(encoding="utf-8")
    check("3. counterfactual.py draws the pairs from main_cir_per_query and reads them",
          "build_pairs(paths.wos_split_results()" in src
          and 'sibling_analysis_dir(out, run_layout.EXTENSIONS, "main_cir_per_query")' in src
          and '/ run_layout.unit_name("context", 1) / run_layout.DETAIL_CIR_MAIN' in src
          and "pairs = read_csv(pairs_path)" in src)
    return finish()


if __name__ == "__main__":
    sys.exit(main())
