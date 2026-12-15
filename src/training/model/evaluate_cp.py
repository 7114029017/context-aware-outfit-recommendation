"""Compatibility-prediction (CP) evaluation of one trained model on the Polyvore Outfits test split: CP AUC and FITB
accuracy.

Adapted from evaluate_cp.py of WangXin93/text-conditioned-outfit-recommendation (MIT License, Copyright (c) 2024 WangX;
third_party/outfit_transformer/LICENSE). The thesis author added the text condition, the seed, the subset filter, the
input locations and the results file; the evaluation itself is the upstream one.
The options, the settings listing, the input files, the data set and the model are set up by shared.py, which the
four training and evaluation scripts share.

Run from inside a working copy of the model code (src/training/evaluate_main_unit.py and the fair-subset unit script
assemble one): the parent folder holds fashionclip_data/ and polyvore_data/polyvore_outfits/. Reads
<exp_root>/cp_<variant>_<all|subset>_seed<seed>/ckpt.pt and appends one row to <exp_root>/results_cp.csv
(seed, variant, subset_tag, outfit_feat_name, auc, fitb_acc), writing the header first when the file is new.

Usage (inside the working copy):
    python evaluate_cp.py --seed 1 --variant NewoutfitUrlTitle \\
        --outfit-feat-name encoded_NewoutfitUrlTitle_en_fashionClip.pkl --exp-root ../experiments \\
        [--subset-ids-path IDS]
"""
import csv
import os

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

import shared
import subset_filter
from dataset import UIUCPolyvorePredictionDataset

# The settings as module globals (device, dtype, model sizes); importing the config also seeds the generators and
# enables TF32. The evaluation draws no random numbers.
from config.cp_cond_hardneg import *  # noqa: E402,F401,F403
import config.cp_cond_hardneg as cfg


def main() -> None:
    """Evaluate one trained CP model on the test split and append its row to results_cp.csv."""
    parser = shared.argument_parser("CP evaluation of one trained model (run inside a working copy).",
                                    "folder with the model folder; results_cp.csv is appended here")
    args = parser.parse_args()
    seed, variant, outfit_feat_name, exp_root = args.seed, args.variant, args.outfit_feat_name, args.exp_root
    subset_tag = shared.subset_tag(args.subset_ids_path)
    exp_dir, ctx, files = shared.start_evaluation("cp", args, cfg)

    test_dat = shared.split_dataset(UIUCPolyvorePredictionDataset, files, 'test', max_item_len,
                                    shared.image_transform(img_size))
    print("Load data complete")
    subset_filter.apply(test_dat, subset_filter.load_ids(args.subset_ids_path))

    model = shared.prediction_model(cfg)
    ckpt_path = os.path.join(exp_dir, "ckpt.pt")
    print(f"Loading checkpoint from: {ckpt_path}")
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model'])
    print(f"Loaded checkpoint from {exp_dir}, best_acc: {checkpoint.get('best_acc', -1)}, epoch: {checkpoint['epoch']}")
    model = model.to(device)

    if compile_model:
        print("compiling the model ...")
        model = torch.compile(model)

    model.eval()

    # CP AUC on the test compatibility questions
    target_lst = []
    output_lst = []
    for outfit, target, set_id in tqdm(test_dat.compatibility_questions):
        outfit_txt = torch.tensor(test_dat.outfit_feats[set_id]).to(device)
        imgs, txts = test_dat.load_outfit(outfit)[:2]
        imgs, txts, mask = test_dat.pad_imgs_and_txts(imgs, txts)
        imgs, txts, mask = imgs.to(device), txts.to(device), mask.to(device)
        with torch.no_grad(), ctx:
            output = model(imgs.unsqueeze(0), txts.unsqueeze(0), mask.unsqueeze(0), outfit_txt=outfit_txt.unsqueeze(0))
        output_lst.append(output['logits'].item())
        target_lst.append(target)
    output_lst = np.array(output_lst)
    target_lst = np.array(target_lst)
    auc = roc_auc_score(target_lst, output_lst)
    print(f'AUC: {auc:.3f}')

    # FITB accuracy on the test questions
    n_questions = 0
    correct = 0
    for outfits, is_correct, set_id in tqdm(test_dat.fitb_questions, desc="compute FITB"):
        answer_score = []
        outfit_txt = torch.tensor(test_dat.outfit_feats[set_id]).to(device)
        for outfit in outfits:
            imgs, txts = test_dat.load_outfit(outfit)[:2]
            imgs, txts, mask = test_dat.pad_imgs_and_txts(imgs, txts)
            imgs, txts, mask = imgs.to(device), txts.to(device), mask.to(device)
            with torch.no_grad(), ctx:
                output = model(imgs.unsqueeze(0), txts.unsqueeze(0), mask.unsqueeze(0),
                               outfit_txt=outfit_txt.unsqueeze(0))
            answer_score.append(output['logits'].item())
        answer_score = np.array(answer_score)
        correct += is_correct[np.argmax(answer_score)]
        n_questions += 1
    acc = correct / n_questions
    print(f'FITB ACC: {acc:.4f}')

    results_file = os.path.join(exp_root, "results_cp.csv")
    file_exists = os.path.exists(results_file)
    with open(results_file, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["seed", "variant", "subset_tag", "outfit_feat_name", "auc", "fitb_acc"])
        writer.writerow([seed, variant, subset_tag, outfit_feat_name, float(auc), float(acc)])


if __name__ == "__main__":
    main()
