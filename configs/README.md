# configs

| File | Content |
|---|---|
| `models.tsv` | every download with its source, repository, pinned revision, local folder and SHA-256 (`scripts/download.sh` reads it) |
| `reproduce_inputs.tsv` | the inputs of each level and step, with their sources (`src/setup/check_inputs.py`) |
| `prompts/clo_estimation.txt` | the CLO estimation (data preparation) |
| `prompts/activity_met_mapping.txt` | the activity and MET selection |
| `prompts/semantic_rewrite.txt` | the context-aware description |
| `prompts/wos_split/system.txt` | the weather / occasion / style split |
| `prompts/judge/phase1_system.txt`, `phase1_task_brief.txt` | judge phase 1: the general checklist C |
| `prompts/judge/phase2_system.txt`, `phase2_intro.txt` | judge phase 2: the weighted checklist C* |
| `prompts/judge/phase3_system_P0.txt`, `phase3_user.txt` | judge phase 3: the scores |
| `prompts/judge/phase3_system_P1.txt`, `phase3_system_P2.txt` | the two rewordings of the prompt-robustness check |
