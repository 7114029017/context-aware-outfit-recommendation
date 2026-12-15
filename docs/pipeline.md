# Pipeline

How the code is organised and what a run does, in order. [reproduce.md](reproduce.md) gives the commands;
`--help` of every entry point and the docstring of every program give the details.

## Repository layout

| Folder | Content |
|---|---|
| `scripts/` | the entry points: `download.sh`, `prepare_data.sh`, `judge.sh`, `human_audit.sh`, `check.sh`, `smoke_test.sh`, the three levels and `refresh_after_judging.sh` |
| `scripts/tools/` | programs a user runs now and then: `acceptance_report.py`, `package_run.py`, `evaluate_fair_subset_unit.py`, `rebuild_collages.py`, `restore_text.py`, `reuse_met.py`, and the two generators of `docs/` (`build_hyperparameters_doc.py`, `build_results_doc.py`) |
| `src/setup/` | the downloads, the checks of the environment and of the model files, the input check of [reproduce.md](reproduce.md) |
| `src/dataprep/` | the data preparation, one program per step, and `steps.py`, which runs them in order |
| `src/training/` | the training stages of a run: checks, the main experiment, the fair-subset ablation; `model/` holds the training and evaluation scripts that run next to the upstream model code |
| `src/reporting/` | collecting and summarising the units, the statistics, the reports of a run, the comparison with the published run |
| `src/analyses/` | the analyses after the training: `secondary/`, `supplementary/` and `extensions/` |
| `src/judge/` | the LLM judging: checklists, scores, prompt robustness |
| `src/human_audit/` | the human audit: sample, forms, analysis |
| `src/common/` | what the steps share: paths and run layout, the training units, the working copy of the model code, input and output, statistics |
| `third_party/outfit_transformer/` | the upstream model code (MIT License), unchanged; `third_party/SHA256SUMS` holds its hashes, checked before every run |
| `configs/` | the pinned models and downloads (`models.tsv`), the inputs of each level (`reproduce_inputs.tsv`), the prompts |
| `data/` | the fixed splits and the reference tables ([data.md](data.md)) |
| `results/frozen/` | the acceptance criteria and the human-audit criteria and sample, frozen before the results were seen, and the acceptance report |
| `environment/` | the Python packages: `requirements.txt` and the full lists of the environments that made the published runs |
| `tests/` | checks that need no GPU, by area; `tests/repo/` checks the code and the documents |
| `runs/` | the runs and data folders (not in git) |

## The model

The outfit transformer (Hybrid Attention) of the upstream code, for two tasks: compatibility prediction (CP) and
conditional item retrieval (CIR). Every item is an image feature and a text feature; the outfit text (the original
title, or the context-aware description) is one more input. The CIR model starts from the CP model of the same unit.

The model scripts never run from the repository: each unit assembles a working copy (`src/common/model_copy.py`)
of the upstream files and of `src/training/model/`, and makes its changes there, each described in its own module:

- the CP decoder is the standard `torch.nn.TransformerDecoderLayer`, with the arguments the code gives it
  (`src/common/standard_decoder.py`);
- the training behaviour (`src/common/training_behavior.py`): **corrected**, the main results, in which the CIR
  hard negatives from epoch 40 are the sampled fine-grained ones; or **archived**, the model code as published, in
  which the hard-negative term uses the random negatives a second time;
- the checkpoint writer (`src/common/checkpoint_writer.py`).

The settings are listed in [hyperparameters.md](hyperparameters.md).

## The data preparation

`scripts/prepare_data.sh` runs `src/dataprep/steps.py` step by step on the 35,140 outfits:

1. the MET candidate list from the Compendium, and the CLO reference tables from the transcribed
   [CLO sources](data.md#the-clo-sources);
2. CLO: Gemma 3 4B IT looks at a collage of the outfit's items and estimates its clothing insulation, with the
   reference tables in the prompt; then the check of the answers and the correction of the outliers;
3. MET: the activity the outfit suits, from the candidate list;
4. the comfort temperature from CLO and MET;
5. the context-aware description of each outfit (Gemma 3 4B IT), from the collage, the original title and the
   temperature;
6. the quality checks and the freeze of every file above;
7. the weather / occasion / style split of each description (Qwen3-VL-32B-Instruct), and the three descriptions
   without one part;
8. the FashionCLIP text features of the four descriptions.

Every step writes a manifest; a step that finished is skipped when the script starts again.

## A run

`scripts/level3_full_rebuild.sh` makes one run folder, `runs/full_<UTC>/`, from a frozen data folder:

| Stage | Program | Output in the run |
|---|---|---|
| checks | `src/training/checks.sh` | the environment, the eight feature files, the splits regenerated and compared with `data/splits/` |
| main experiment | `src/training/main.sh` | `main/<condition>_seed<seed>/` for 2 conditions x 5 seeds, `main/collected/`, `main/summary/` |
| fair-subset ablation | `src/training/ablation.sh` | `ablation/fair_subset_reconstruction/`, `ablation/runs/` for 5 conditions x 5 seeds, `ablation/summary/` |
| secondary analyses | `src/analyses/secondary.sh` | `secondary/`: temperature records, target clues, the judges' agreement and robustness, the human audit |
| reports and statistics | `src/reporting/` | `results_report/`, the run summary, `statistics/` |
| supplementary analyses | `src/analyses/supplementary.sh` | `supplementary/`: input data, manuscript values, judge audit, MET reference, checklist coverage |
| extension analyses | `src/analyses/extensions.sh` | `extensions/`: text length, temperature sensitivity, counterfactual, Two-Tower, color, figures, reliability, text swap, outfit generation |
| final report | `src/reporting/final_report.sh` | `published_run_comparison.*`, `ITEMS_STATUS.*`, `FINAL_SUMMARY.txt` |

A unit trains CP for 100 epochs, then CIR for 100 epochs from the best CP checkpoint, and evaluates both on the
test set; the best checkpoints and a manifest with their SHA-256 stay in the unit folder. The run records its data
folder (`data_source.txt`), its training behaviour (`training_behavior.txt`), the environment (`environment/`) and
the git state, and writes `RUN_STATUS.txt` (PASSED when every stage finished). An analysis that misses an optional
input or the GPU is skipped and named, and does not change the results of the units.

## Judging and human audit

`scripts/judge.sh` runs `src/judge/` on a frozen data folder: each judge (Qwen3-VL-32B-Instruct, Gemma-3-27B-it)
writes a general checklist C from six example descriptions with their collages (phase 1), then a weighted checklist C*
from six examples and C (phase 2), then scores every outfit's description against its collage with C* (phase 3). The
prompt-robustness check scores 150 outfits again with the same prompt and with two rewordings.

`scripts/human_audit.sh` samples 30 outfits from the judge scores (low, high and conflicting scores), makes a blind
web form for two reviewers, and compares their answers with the judges' (`src/human_audit/`). The analyses of a run
read the judge scores and the audit from its data folder; `scripts/refresh_after_judging.sh` redoes them after new
scores or answers.
