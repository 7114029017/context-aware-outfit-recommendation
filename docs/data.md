# Data

## Polyvore Outfits

The experiments use the disjoint split of Polyvore Outfits, downloaded by `bash scripts/download.sh` from the Hugging
Face dataset `Stylique/Polyvore` at the revision pinned in `configs/models.tsv`. Polyvore Outfits is used under its
own terms: its images and its original text are not redistributed (see
[reproduce.md](reproduce.md#third-party-text-and-images)).

| Split | Outfits | Evaluation |
|---|---:|---|
| train | 16,995 | |
| valid | 3,000 | |
| test | 15,145 | CP: 30,290 outfits (positive and negative); FITB: 15,145 questions with four answers; CIR: 9,311 queries (the FITB questions whose answer's fine-grained category reaches a pool of 3,000 candidates) |

`data/splits/source_dataset_manifest.json` records the SHA-256, size and counts of the Polyvore files these splits
come from. Every run regenerates the splits from the Polyvore files first (`src/dataprep/freeze_splits.py`) and stops
when a file differs from `data/splits/`.

## In the repository: `data/`

| Folder | Content |
|---|---|
| `data/splits/` | the outfit IDs of each split (`train_ids.csv`, `validation_ids.csv`, `test_ids.csv`), of the CP, FITB and CIR test sets (`cp_ids.csv`, `fitb_ids.csv`, `or_ids.csv`), `source_dataset_manifest.json` and `SHA256SUMS.txt` |
| `data/references/clo_sources/` | the five CLO tables that you transcribe ([below](#the-clo-sources)); only its README is in the repository |
| `data/judge/` | the 150 outfits of the prompt-robustness check of the judges |
| `data/restore_map.json` | the map that restores the third-party text of the published files ([reproduce.md](reproduce.md#third-party-text-and-images)) |
| `data/release_fingerprints.tsv` | every published file that differs from the file it was made from, with the reasons and its SHA-256 before the release, restored and published ([results.md](results.md#paths-and-names-in-the-published-files)) |
| `data/former_paths.tsv` | today's file for each former path that the records of the published data folder and runs name |

The fair subset of the ablation holds the outfits whose description has a weather, an occasion and a style part (the
factor split found all three). Every run rebuilds it from its own data folder (`src/training/rebuild_fair_subset.py`,
into `RUN/ablation/fair_subset_reconstruction/`) and trains on that one: in the published run 21,596 outfits (10,069
train, 1,728 valid, 9,799 test) with 3,087 CIR queries.

## Reference tables you obtain yourself

The data preparation needs two reference tables that are not distributed, because the terms of their sources do not
allow it or do not clearly allow it. Levels 1 to 3 of [reproduce.md](reproduce.md) need neither.

### The CLO sources

The CLO step puts two tables of clothing insulation values into its prompt. `src/dataprep/clo_reference.py` builds
them from five tables of three publications, which you transcribe into `data/references/clo_sources/`:

| File | Publication and table | Columns | Rows |
|---|---|---|---:|
| `ashrae55_2010h_ensembles.csv` | ANSI/ASHRAE Standard 55-2010 Addendum h, Table 5.2.2.2A "Clothing Insulation Values for Typical Ensembles" | `no,group,garments_included,Icl_clo` | 17 |
| `ashrae55_2010h_garments.csv` | the same addendum, Table 5.2.2.2B "Garment Insulation" | `section,garment,Iclu_clo` | 55 |
| `rp1760_ensembles.csv` | Smallcombe, Hodder, Kuklane, Młynarczyk, Loveday, Petersson, Halder and Havenith, "Updated Database of Clothing Thermal Insulation and Vapor Permeability Values of Western Ensembles for Use in ASHRAE Standard 55, ISO 7730, and ISO 9920; Results of ASHRAE RP-1760", ASHRAE Transactions 127(1), 2021, Tables 1 and 2 (standing posture) and the appendix | `table,ref,garments,IT_clo,Icl_clo` | 70 |
| `zhao2025_garments.csv` | Zhao, Yang, Yan, Liu, Gao and Zhai, "Reliability of Lookup Table Methods for Clothing Insulation: Experimental Verification Using Typical Garments", SSRN preprint 5357611, Tables 1 and 2 | `code,name,est_min_clo,est_max_clo,est_avg_clo,est_sd_clo,measured_clo` | 34 |
| `zhao2025_ensembles.csv` | the same preprint, Table 3 and Appendix B | `code,components,est_min_clo,est_max_clo,est_avg_clo,est_sd_clo,measured_clo` | 16 |

The addendum is a free PDF on [ashrae.org](https://www.ashrae.org/File%20Library/Technical%20Resources/Standards%20and%20Guidelines/Standards%20Addenda/55_2010_h_Final.pdf),
the RP-1760 paper is open access in the [Loughborough University repository](https://hdl.handle.net/2134/12816551.v1),
and the preprint is on [SSRN](https://doi.org/10.2139/ssrn.5357611).

Every file is UTF-8 CSV with the header line of the table above, one line per row of the publication in its order,
names and values as printed, a field that holds a comma in double quotes, LF line ends and a line end after the last
row. In detail:

- `ashrae55_2010h_ensembles.csv`: `no` is the row number, 1 to 17; `group` the group of the table (Trousers,
  Skirts/Dresses, Shorts, Overalls/Coveralls, Athletic, Sleepwear); an ensemble that the table gives as another one
  plus garments is written as printed, for example `#2 plus suit jacket`.
- `ashrae55_2010h_garments.csv`: `section` is the section of the table (Underwear, Footwear, Shirts and Blouses,
  Trousers and Coveralls, Dress and Skirts, Sweaters, Suit Jackets and Vests, Sleepwear and Robes).
- `rp1760_ensembles.csv`: `table` is `1_male_standing` (Table 1, 31 ensembles) or `2_female_standing` (Table 2, 39);
  `ref` the database reference of the ensemble: `ASTM` and 1 to 30 in Table 1, 31 to 69 in Table 2 (without its `ASTM`
  row); `garments` the garments of the ensemble as the appendix lists them, separated by ` | `; `IT_clo` the total
  insulation IT and `Icl_clo` the clothing insulation Icl, both in clo.
- `zhao2025_garments.csv`: `code` U1 to U20 (upper) and L1 to L14 (lower garments); `zhao2025_ensembles.csv`: `code`
  T1 to T16, `components` the codes of its garments joined by `+` (`U1+L1`).

`clo_reference.py` stops and names the files that are missing. It compares every file with the SHA-256 of the
transcription that the published data were built from (`SOURCE_FILES` in the script) and warns when one differs: a
differing transcription gives other CLO tables and so other data. The CLO tables of the thesis are not distributed
either; no step needs them.

### The MET candidate list

The MET step chooses each outfit's activity from a list that `src/dataprep/met_list.py` builds from the official PDF
of the 2024 Adult Compendium of Physical Activities (`bash scripts/download.sh --with-compendium`, checked against its
SHA-256). The list holds the Compendium's descriptions, so neither it nor the thesis's list is distributed, and
in the published data folder each description that a MET step chose is a marker named by its activity code
(`{{met:CODE}}`, `src/dataprep/compendium_text.py`). `met_list.py --rows FILE` writes all 1,111 activities of the
PDF, from which `scripts/tools/restore_text.py` fills the descriptions back.
`src/analyses/supplementary/met_reference_check.py` compares the rebuilt list with the thesis's list through a
recorded SHA-256 of its activity codes, headings and MET values.

## The data folder

The data preparation (`bash scripts/prepare_data.sh --out-dir DATA`) writes one data folder; the published one is
`runs/dataprep_v1_clofix` (Release asset `tors_data.tar`). Training, analyses, judging and the human audit read the data
folder named by `TORS_DATA_DIR`. The published folder leaves out the collage images (Polyvore photos) and the folders
`met_list/` and `clo_reference/`, whose sources may not be distributed ([above](#reference-tables-you-obtain-yourself)):
`met_list.py` and `clo_reference.py` rebuild the two tables, and `freeze/SHA256SUMS` holds their SHA-256. It has no
`features/` either ([reproduce.md](reproduce.md#the-context-features) rebuilds them). Its text files hold no Polyvore
text and no Compendium descriptions: the columns that copy Polyvore text are empty, and the titles quoted in model
outputs and the activity descriptions are markers. `scripts/tools/restore_text.py` fills them back and puts the SHA-256
of the restored files back into `freeze/SHA256SUMS` and the manifests, which name the published files until then
([reproduce.md](reproduce.md#third-party-text-and-images)).

| Folder | Content |
|---|---|
| `met_list/` | the MET candidate list from the Compendium (not in the published folder) |
| `clo_reference/` | the CLO reference tables built from the [CLO sources](#the-clo-sources) (not in the published folder) |
| `clo/` | the CLO of each outfit (Gemma 3 4B IT on a collage of its items), the check and the outlier correction |
| `met/` | the activity and MET of each outfit |
| `temperature/` | the comfort temperature from CLO and MET |
| `describe/` | the context-aware description of each outfit (Gemma 3 4B IT) |
| `freeze/` | the data freeze: `data_freeze_manifest.json` and `SHA256SUMS` of every file above, and the quality checks |
| `wos/` | the factor split: each description split into its weather, occasion and style parts (Qwen3-VL-32B-Instruct), and the three descriptions without one part |
| `features/` | the FashionCLIP text features of the context-aware description and of the three descriptions without one part (not in the published folder: [rebuilt from `wos/`](reproduce.md#the-context-features)) |
| `fashionclip_data/` | links to the eight feature files the training reads: the four of `features/` and the four upstream files |
| `judge/` | the checklists and scores of both judges and the prompt-robustness comparisons |
| `human_audit/` | the 30-outfit sample, the reviewers' answers and their analysis |
| `timings.tsv` | the duration of each step |

Each step writes a manifest with its inputs, settings and the SHA-256 of its outputs. After the freeze, every
program that reads the data checks it against the freeze (`src/dataprep/data_freeze.py`); a changed file stops it.
The published data folder has no collage images (`describe/collages_*`, `clo/collages_*_demo`): they are made of
Polyvore photos. `scripts/tools/rebuild_collages.py` rebuilds them byte for byte from the Polyvore images.

## Features

The model reads eight feature files:

| File | Content | Source |
|---|---|---|
| `img_feats_fashionClip.pkl` | FashionCLIP features of the item images | upstream (`download.sh --with-upstream-features`) |
| `encoded_title_description_distiluse-base-multilingual-cased-v2.pkl` | text features of the item titles and descriptions | upstream |
| `encoded_category_distiluse-base-multilingual-cased-v2.pkl` | text features of the item categories | upstream |
| `encoded_outfitUrlTitle_en_fashionClip.pkl` | FashionCLIP features of the original outfit titles | upstream |
| `encoded_NewoutfitUrlTitle_en_fashionClip.pkl` | FashionCLIP features of the context-aware descriptions | data folder, `features/` ([rebuilt](reproduce.md#the-context-features) for the published folder) |
| `encoded_no_weather_outfitUrlTitle_en_fashionClip.pkl` and the `no_occasion`, `no_style` files | the descriptions without one part | data folder, `features/` |

The four upstream files were published with the upstream model code; `scripts/download.sh` fetches them from the
Google Drive folder its README links and checks each against the SHA-256 in `configs/models.tsv`.

## Prompts

`configs/prompts/` holds every prompt: the CLO estimation, the activity and MET selection, the description
(`semantic_rewrite.txt`), the weather / occasion / style split and the three phases of the judges. The manifests
record the SHA-256 of the prompt each step used.
