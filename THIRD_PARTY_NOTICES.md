# Third-party notices

The MIT License in [LICENSE](LICENSE) covers the code and the documentation written for this repository, and
[LICENSE-DATA.md](LICENSE-DATA.md) the data made for this work. The material below keeps its own terms.

## Upstream model code

`third_party/outfit_transformer/` is the code of X. Wang and Y. Zhong, "Text-Conditioned Outfit Recommendation With
Hybrid Attention Layer", IEEE Access 12 (2024), 281–293, https://doi.org/10.1109/ACCESS.2023.3346933, from
https://github.com/WangXin93/text-conditioned-outfit-recommendation. It is under the MIT License, Copyright (c) 2024
WangX (`third_party/outfit_transformer/LICENSE`), and is kept unchanged (`third_party/SHA256SUMS`). The seven files of
`src/training/model/` are adapted from it and say so at their top.

## Polyvore Outfits

The experiments use the disjoint split of Polyvore Outfits: M. I. Vasileva, B. A. Plummer, K. Dusad, S. Rajpal,
R. Kumar and D. A. Forsyth, "Learning Type-Aware Embeddings for Fashion Compatibility", ECCV 2018,
https://doi.org/10.1007/978-3-030-01270-0_24. The official copy on Hugging Face (`mvasil/polyvore-outfits`) carries
the licence tag CC BY 4.0 and states that access is "intended solely for academic and non-profit research purposes"
and that "The dataset authors do not own the copyright to the underlying images or metadata."

`scripts/download.sh` downloads the metadata and split files, and with `--with-images` the images, from the mirror
`Stylique/Polyvore` at a pinned revision (`configs/models.tsv`), because only the mirror still holds the original
JSON files. The terms of the official copy apply.

Not redistributed: the Polyvore images and the original Polyvore text (outfit and item titles, url names). The
published files keep the columns that held Polyvore text empty, and the Polyvore titles quoted in model outputs are
markers (`{{pv:...}}`: the outfit or item, which of its names and which words, never the words themselves);
`python scripts/tools/restore_text.py` puts the text back from your own download and checks every file
against its SHA-256, and `python scripts/tools/rebuild_collages.py`
rebuilds the collage images from the downloaded images. The outfit and item identifiers are kept, so that every record
can be joined with Polyvore Outfits.

## Upstream features

`bash scripts/download.sh --with-upstream-features` downloads four feature files that the upstream project computed
(item image, item text, item category and outfit title features) from the Google Drive folder its README links. They
are not redistributed here.

## Models

| Model | Used for | Terms |
|---|---|---|
| Gemma 3 4B IT (Kaggle `google/gemma-3/Transformers/gemma-3-4b-it`, version 1) | the descriptions, CLO and MET | Gemma Terms of Use |
| Gemma 3 27B IT (Hugging Face `google/gemma-3-27b-it`) | judge B: checklist and scores | Gemma Terms of Use |
| Qwen3-VL-32B-Instruct (Hugging Face `Qwen/Qwen3-VL-32B-Instruct`) | the weather, occasion and style split; judge A | Apache-2.0 |
| FashionCLIP (Hugging Face `patrickjohncyh/fashion-clip`) | the text features of the descriptions, the counterfactual analysis, the outfit generation | MIT |
| nomic-embed-text-v2-moe (Hugging Face `nomic-ai/nomic-embed-text-v2-moe`, with its model code `nomic-ai/nomic-bert-2048`) | the checklist coverage | Apache-2.0 |
| distiluse-base-multilingual-cased-v2 (sentence-transformers) | the upstream item text and category features | Apache-2.0 |

`scripts/download.sh` downloads the pinned versions in `configs/models.tsv` for local use; the upstream project
computed the distiluse features. No model weights are included here, and no checkpoints of the recommender either.
Gemma is provided under and subject to the Gemma Terms of Use found at https://ai.google.dev/gemma/terms. Under those
terms Google claims no rights in the outputs generated with Gemma, and outputs are not Model Derivatives; the
descriptions, CLO and MET answers and judge outputs made with Gemma are provided as research data.

## 2024 Adult Compendium of Physical Activities

S. D. Herrmann, E. A. Willis, B. E. Ainsworth, et al., "2024 Adult Compendium of Physical Activities: A third update
of the energy costs of human activities", Journal of Sport and Health Science 13(1) (2024), 6–12,
https://doi.org/10.1016/j.jshs.2023.10.010, and https://pacompendium.com. The site states: "Researchers may download
the compendium for use in their research." and "Please do not change MET values or combine activities with different
MET levels."

`bash scripts/download.sh --with-compendium` downloads the official PDF for local use, and
`python src/dataprep/met_list.py` builds the MET candidate list from it; neither the PDF nor the list is
redistributed. The data folder keeps, unchanged, the MET values of the activities chosen for the outfits; their
descriptions are markers named by the activity code (`{{met:...}}`), and `python scripts/tools/restore_text.py`
fills them back from the activities that `met_list.py --rows` extracts from your own copy of the PDF.

## Clothing-insulation publications

The CLO step uses tables of three publications. They are not redistributed;
[docs/data.md](docs/data.md#the-clo-sources) says where to get them and how to transcribe the tables:

- ANSI/ASHRAE Addendum h to ANSI/ASHRAE Standard 55-2010 (ASHRAE): its PDF is for personal use only.
- J. Smallcombe et al., "Updated Database of Clothing Thermal Insulation and Vapor Permeability Values of Western
  Ensembles for Use in ASHRAE Standard 55, ISO 7730, and ISO 9920; Results of ASHRAE RP-1760", ASHRAE Transactions
  127(1) (2021): open access under CC BY-NC-ND 4.0.
- Zhao et al., "Reliability of Lookup Table Methods for Clothing Insulation: Experimental Verification Using Typical
  Garments", SSRN preprint 5357611, https://doi.org/10.2139/ssrn.5357611.

## Python packages

The packages listed in `environment/` are installed separately and keep their own licences.
