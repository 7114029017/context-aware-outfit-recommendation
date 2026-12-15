# Limitations

What the results do and do not show, and what limits their reproduction.

## The results

- **Five seeds.** Every comparison pairs five seeds per condition. The confidence intervals are wide for the small
  metrics: Recall@1 of the main experiment is not significant (its interval includes zero), and 8 of the 15
  single-factor removals in the ablation are not ([results.md](results.md)). The effect sizes (Cohen's dz) are over
  five paired differences.
- **Generated descriptions.** The context descriptions, and the CLO and MET values behind their comfort
  temperatures, are estimated by a language model from a collage of the outfit's items; they are not measured. The
  CLO outliers are corrected by a fixed rule, and the comfort temperature formula holds only within a range of CLO
  and MET: `extensions/temperature_sensitivity/` repeats the CIR results without the outfits outside it.
- **The target item is in the collage.** A description is written from the whole outfit, so it can name the item
  that a CIR query hides. The target-clue audit (`supplementary/paper_value_checks/`, `secondary/target_clue/`)
  counts the descriptions that hold category words or tokens of the target item.
- **The fair subset depends on the data.** The ablation uses the outfits whose description the factor split divided
  into all three parts. Each data folder gives its own subset (21,596 outfits in the published run), so the
  ablation of another data folder is on other outfits.
- **LLM judges.** The quality of the descriptions is scored by two language models with checklists they wrote
  themselves. The human audit covers 30 outfits and two reviewers; it checks the judges, it does not replace them.
  The judge scores are not used by the training.
- **One architecture, one dataset.** The main results use the outfit transformer on Polyvore Outfits (disjoint
  split). The Two-Tower check (manuscript Table 8) retrains a second, simpler architecture on the same data.

## The model code

- **The CIR hard negatives.** In the model code as published, the CIR dataset samples ten fine-grained hard
  negatives from epoch 40, but loads the ten random negatives a second time instead, so the hard-negative term never
  sees them. The main results use the corrected line; the legacy run (`--training-behavior archived`) trains with
  the code unchanged. `src/common/training_behavior.py` shows both lines.
- **The CP decoder.** The published model file builds the CP decoder from a class it does not define; every run
  uses the standard `torch.nn.TransformerDecoderLayer` with the same arguments, which the file keeps commented out
  (`src/common/standard_decoder.py`).

## Reproduction

- **Same hardware, same numbers.** Retraining a unit gives byte-identical checkpoints and metrics on the same GPU
  type and software (NVIDIA RTX PRO 6000 Blackwell, PyTorch 2.9.1 with CUDA 13.0). Other GPUs give small
  differences, so level 2 lists them and level 3 compares the conclusions with the published run.
- **Language models differ across machines.** Their generation is not bit-identical on another GPU, so a data
  folder prepared elsewhere differs from the published one, and so does everything trained from it. The published
  data folder is the input of levels 1 to 3; the data preparation shows the procedure.
- **Tied scores.** Judge scores take few values, and numpy's default sort orders ties differently depending on the
  CPU. The pipeline orders tied scores by outfit number (`src/common/tie_order.py`), so the results do not depend
  on the machine.
- **External sources.** Polyvore Outfits, its images, the upstream feature files, the models and the Compendium are
  downloaded from their publishers at pinned versions and checked against SHA-256. If a publisher removes a file,
  that input can no longer be fetched; Gemma 3 4B IT and Gemma-3-27B-it also need the consent of their licence.
- **Polyvore text and images, Compendium descriptions.** They are not redistributed: the published files keep the
  Polyvore columns empty, the quoted titles and the activity descriptions are markers, and the data folder has no
  collages and no context features. Restored from your own Polyvore download and Compendium PDF, every file is the
  experiment's again, apart from the paths and names that the release replaces in every state
  ([results.md](results.md#paths-and-names-in-the-published-files),
  [reproduce.md](reproduce.md#third-party-text-and-images)), and the context features are rebuilt byte for byte on the
  GPU type of the experiment ([reproduce.md](reproduce.md#the-context-features)).
- **Comparisons with the thesis's original files.** While the code was rebuilt, its results were also compared with
  files kept from the original thesis work. Those files are not public, so these comparisons and the code that runs
  them stay in the authors' private archive. They are not part of the reproduction described here, and the tests of
  this repository neither run nor count them.
