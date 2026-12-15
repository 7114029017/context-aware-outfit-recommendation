# Hyperparameters

Every setting of the training and of the language-model steps, read from the code that applies it. This file is written
by `python scripts/tools/build_hyperparameters_doc.py`; do not edit it by hand (`tests/repo/test_docs.py` checks that it
matches the code).

## Training units

A unit is one text condition and one seed (`src/common/units.py`). Seeds: 1,2,3,4,5. The main experiment trains
original, context with every seed (10 units); the fair-subset ablation trains all five conditions with every seed (25
units).

| Condition | Variant name in the model code | Outfit text feature file |
|---|---|---|
| original | `outfitUrlTitle` | `encoded_outfitUrlTitle_en_fashionClip.pkl` |
| context | `NewoutfitUrlTitle` | `encoded_NewoutfitUrlTitle_en_fashionClip.pkl` |
| no_weather | `no_weather` | `encoded_no_weather_outfitUrlTitle_en_fashionClip.pkl` |
| no_occasion | `no_occasion` | `encoded_no_occasion_outfitUrlTitle_en_fashionClip.pkl` |
| no_style | `no_style` | `encoded_no_style_outfitUrlTitle_en_fashionClip.pkl` |

## Outfit transformer (CP and CIR training)

Upstream configuration, `third_party/outfit_transformer/config/base_config.py` (the CP and CIR configurations import it
unchanged):

| Setting | Value | Line |
|---|---|---:|
| `img_inp_size` | `512` | 35 |
| `img_emb_size` | `64` | 36 |
| `txt_inp_size` | `512` | 37 |
| `txt_emb_size` | `64` | 38 |
| `outfit_txt_inp_size` | `512` | 39 |
| `nhead` | `16` | 40 |
| `num_layers` | `3` | 41 |
| `dropout` | `0.1` | 42 |
| `use_outfit_txt` | `True` | 43 |
| `polyvore_split` | `'disjoint'` | 46 |
| `max_item_len` | `16` | 47 |
| `img_size` | `224` | 48 |
| `dtype` | `'float16'` | 11 |
| `batch_size` | `50` | 50 |
| `epochs` | `100` | 59 |
| `learning_rate` | `5e-05` | 60 |
| `margin` | `0.3` | 62 |
| `hard_negatives_start_epoch` | `40` | 69 |
| `eval_interval_epochs` | `1` | 29 |
| `init_from` | `'scratch'` | 30 |
| `compile_model` | `False` | 12 |

Set in the training code:

| What | Code | Where |
|---|---|---|
| optimizer | `optimizer = optim.Adam(model.parameters(), lr=cfg.learning_rate)` | `src/training/model/shared.py:238` |
| learning-rate schedule | `scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 1.0, gamma=0.5)` | `src/training/model/shared.py:239` |
| schedule step (CP) | `if epoch % 10 == 0:` | `src/training/model/train_cp.py:139` |
| schedule step (CIR) | `if epoch % 10 == 0:` | `src/training/model/train_cir.py:166` |

The CIR model starts from the CP model of the same unit. The training behaviour (corrected CIR hard negatives, or the
model code as published) is described in `src/common/training_behavior.py`.

## Two-Tower check

Module constants of `src/analyses/extensions/two_tower.py`:

| Constant | Value | Note |
|---|---|---|
| `TABLE8_METRICS` | `("cp_test_auc", "cp_test_fitb_acc", "recall@10", "recall@30", "recall@50", "mean_rank", "median_rank")` |  |
| `MAX_ITEM_LEN` | `16` |  |
| `ITEM_DIM` | `1024` | FashionCLIP image 512 + item text 512 |
| `TEXT_DIM` | `512` | outfit-level FashionCLIP text embedding |
| `CATEGORY_DIM` | `512` | category text embedding |
| `CP_EPOCHS` | `100` | the default; replaced at run time from the options |
| `OR_EPOCHS` | `100` | the default; replaced at run time from the options |
| `BATCH_SIZE` | `256` |  |
| `LEARNING_RATE` | `1e-3` |  |
| `WEIGHT_DECAY` | `1e-4` |  |
| `DROPOUT` | `0.15` |  |
| `HIDDEN_DIM` | `512` |  |
| `EMBED_DIM` | `256` |  |
| `NUM_WORKERS` | `0` |  |
| `MIN_CANDIDATES_PER_FG` | `3000` |  |
| `K_LIST` | `[1, 3, 5, 10, 30, 50]` |  |
| `TRAIN_LIMIT` | `None` | the default; replaced at run time from the options |
| `VALID_LIMIT` | `None` | the default; replaced at run time from the options |
| `TEST_LIMIT` | `None` | the default; replaced at run time from the options |
| `DEVICE` | `'cpu'` | the default; replaced at run time from the options |
| `RESULTS_FOLDER` | `'results'` | <out>/results/: the results of every training, by variant and seed |
| `PIN_MEMORY` | `False` | the default; replaced at run time from the options |

## Language models

Models at the revisions pinned in `configs/models.tsv` (`scripts/download.sh` fetches them):

| Step | Program | Models |
|---|---|---|
| CLO of each outfit (data preparation) | `src/dataprep/clo_estimate.py` | `google/gemma-3/Transformers/gemma-3-4b-it` (Kaggle version 1) |
| activity and MET of each outfit | `src/dataprep/met_select.py` | `google/gemma-3/Transformers/gemma-3-4b-it` (Kaggle version 1) |
| context-aware descriptions | `src/dataprep/describe.py` | `google/gemma-3/Transformers/gemma-3-4b-it` (Kaggle version 1) |
| weather / occasion / style split of each description | `src/dataprep/wos_split.py` | `Qwen/Qwen3-VL-32B-Instruct` (0cfaf48183f594c314753d30a4c4974bc75f3ccb) |
| judge checklists C and C* (phases 1 and 2) | `src/judge/judge_checklist.py` | `Qwen/Qwen3-VL-32B-Instruct` (0cfaf48183f594c314753d30a4c4974bc75f3ccb), `google/gemma-3-27b-it` (005ad3404e59d6023443cb575daa05336842228a) |
| judge scores (phase 3, also the robustness prompts) | `src/judge/shared.py` | `Qwen/Qwen3-VL-32B-Instruct` (0cfaf48183f594c314753d30a4c4974bc75f3ccb), `google/gemma-3-27b-it` (005ad3404e59d6023443cb575daa05336842228a) |

Token limits of the judge checklists (`src/judge/shared.py`, `JUDGES`):

| Judge | Phase 1 (checklist C) | Phase 2 (checklist C*) |
|---|---:|---:|
| gemma (`google/gemma-3-27b-it`) | 1000 | 1200 |
| qwen (`Qwen/Qwen3-VL-32B-Instruct`) | 10000 | 30000 |

Decoding settings, as the programs call the models. `generate_answer()` (`src/dataprep/vision_steps.py`) passes only the
token limit; the other settings are the model's own generation configuration.

`src/dataprep/clo_estimate.py`:

```python
# line 267
vs.generate_answer(pipe, messages, 500)
```

`src/dataprep/met_select.py`:

```python
# line 201
vs.generate_answer(pipe, messages, 1000)
```

`src/dataprep/describe.py`:

```python
# line 237
vs.generate_answer(pipe, messages, 100)
```

`src/dataprep/wos_split.py`:

```python
# line 553
model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=DO_SAMPLE, temperature=TEMPERATURE)
DO_SAMPLE = False
MAX_NEW_TOKENS = 256
TEMPERATURE = 0.0
```

`src/judge/judge_checklist.py`:

```python
# line 139
model.generate(**inputs, max_new_tokens=max_new, do_sample=False, top_p=1.0)
# line 145
model.generate(**inputs, max_new_tokens=max_new, min_new_tokens=100, do_sample=False, top_p=1.0, top_k=0)
```

`src/judge/shared.py`:

```python
# line 237
M_score.generate(**inputs, max_new_tokens=15000, min_new_tokens=130, do_sample=False, top_p=1.0, top_k=0, repetition_penalty=1.05)
```
