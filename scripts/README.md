# scripts

The entry points. Run them from the repository root; `--help` lists the options of each, and
[docs/reproduce.md](../docs/reproduce.md) gives the order.

| Script | What it does |
|---|---|
| `download.sh` | Polyvore Outfits, the upstream feature files, the optional downloads and the models, at pinned versions |
| `check.sh` | checks the setup without training |
| `smoke_test.sh` | the checks, then one short training unit (about a minute on a GPU) |
| `level1_recompute_tables.sh` | level 1: recompute the result tables of the published runs |
| `level2_retrain_one_unit.sh` | level 2: retrain one unit and compare it with the published run |
| `level3_full_rebuild.sh` | level 3: train a whole run and do every analysis |
| `prepare_data.sh` | the data preparation with language models |
| `judge.sh` | the LLM judging of a frozen data folder |
| `human_audit.sh` | the human audit: criteria, practice forms, sample, analysis |
| `refresh_after_judging.sh` | redo the outputs of a run that read the judge scores and the human audit |

`tools/` holds the programs used now and then: `acceptance_report.py`, `package_run.py`,
`evaluate_fair_subset_unit.py`, `rebuild_collages.py`, `restore_text.py`, `reuse_met.py`, and the
generators of `docs/hyperparameters.md` and `docs/results.md` (`build_hyperparameters_doc.py`, `build_results_doc.py`).
