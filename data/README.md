# data

The fixed inputs that are part of the repository, and the records of the release;
[docs/data.md](../docs/data.md) describes each file.

| Path | Content |
|---|---|
| `splits/` | the outfit IDs of the splits and of the CP, FITB and CIR test sets (`train_ids.csv`, `validation_ids.csv`, `test_ids.csv`, `cp_ids.csv`, `fitb_ids.csv`, `or_ids.csv`), `source_dataset_manifest.json`, `SHA256SUMS.txt` |
| `references/clo_sources/` | where you put the five CLO tables you transcribe from three publications; not distributed, so only its README is in the repository ([docs/data.md](../docs/data.md#the-clo-sources)) |
| `judge/` | the 150 outfits of the prompt-robustness check (`prompt_robustness_sample_ids.csv`) |
| `restore_map.json` | the map that restores the third-party text of the published files (`scripts/tools/restore_text.py`) |
| `release_fingerprints.tsv` | every published file that differs from the file it was made from, with the reasons and its SHA-256 before the release, restored and published |
| `former_paths.tsv` | today's file for each former path that the records of the published data folder and runs name |

The data folders made by the data preparation are under `runs/` (not in git).
