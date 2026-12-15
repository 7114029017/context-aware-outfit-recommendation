# Data licence

Copyright (c) 2026 Kuan-Cheng Lin, Min-Chen Wu, Guo-You Zhao, Fu-Yu Ku, and Junyi Wu

The data listed under [Covered](#covered) were made for this work by its authors. They are licensed under the
Creative Commons Attribution-NonCommercial 4.0 International licence (CC BY-NC 4.0,
https://creativecommons.org/licenses/by-nc/4.0/). The code and the documentation are under the MIT License
([LICENSE](LICENSE)). Material of others keeps its own terms ([THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)); this
licence gives no rights in it.

## Covered

The data folder, Release asset `tors_data.tar` (`runs/dataprep_v1_clofix/`):

| Folder | Data | Made with |
|---|---|---|
| `clo/` | the clothing insulation (CLO) estimated for each of the 35,140 outfits, the model's answers, their checks and the corrected outliers | Gemma 3 4B IT, from a collage of the outfit's items |
| `met/` | the activity chosen for each outfit and its MET value, with the model's answers | Gemma 3 4B IT, from the MET candidate list |
| `temperature/` | the comfort temperature of each outfit and its flags | computed from CLO and MET |
| `describe/` | the context-aware description of each outfit | Gemma 3 4B IT |
| `wos/` | the split of each description into weather, occasion and style, and the descriptions without one part | Qwen3-VL-32B-Instruct |
| `judge/` | the checklists and scores of the two LLM judges, and the prompt-robustness check | Qwen3-VL-32B-Instruct, Gemma 3 27B IT |
| `human_audit/`, `human_audit_practice/`, `human_audit_practice2/` | the human audit and its two practice rounds: samples, criteria, answers and summaries, under reviewer codes | two reviewers |
| `freeze/`, `.done/`, `timings.tsv`, `manifest_reuse_met.json` | the checks, records and timings of the data preparation | the data preparation |

The outputs of the two runs, Release assets `tors_main_outputs.tar` and `tors_legacy_outputs.tar`: the metrics,
logs, records, tables and figures of the training and the analyses.

In the repository: the frozen records under `results/frozen/`, the 150 outfits of the prompt-robustness check
(`data/judge/prompt_robustness_sample_ids.csv`), the map that restores the third-party text (`data/restore_map.json`),
the table of the files that the release changed (`data/release_fingerprints.tsv`) and today's files for the former paths
that the records name (`data/former_paths.tsv`).

## Not covered

- **Polyvore Outfits.** The data describe outfits of Polyvore Outfits and name them and their items by its
  identifiers. The identifiers, the split lists under `data/splits/` that are made of them, and the dataset's images
  and text keep the terms of Polyvore Outfits. The published files hold no Polyvore images and no Polyvore text: the
  columns that held it are empty, and the Polyvore titles quoted in model outputs are markers that name the outfit or
  item but hold none of its words. `python scripts/tools/restore_text.py` puts both back from your own copy.
- **The 2024 Adult Compendium of Physical Activities.** The MET values of the activities chosen for the outfits are
  the Compendium's. Their descriptions are not published: each is a marker named by its activity code, which
  `python scripts/tools/restore_text.py` fills from your own copy of the Compendium PDF.
- **Third-party models, code and publications.** None of them is redistributed here.

Because the data describe Polyvore Outfits, their use is also subject to its terms, which limit it to academic and
non-profit research ([THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md#polyvore-outfits)).

## Attribution

Cite this work as [CITATION.cff](CITATION.cff) gives it, and Polyvore Outfits as M. I. Vasileva et al., "Learning
Type-Aware Embeddings for Fashion Compatibility", ECCV 2018.
