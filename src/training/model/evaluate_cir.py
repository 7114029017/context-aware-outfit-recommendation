"""Complementary-item retrieval (CIR) evaluation of one trained model on the Polyvore Outfits test split:
Recall@1/3/5/10/30/50 (outfit recommendation, OR, in the thesis).

Adapted from evaluate_cir.py of WangXin93/text-conditioned-outfit-recommendation (MIT License, Copyright (c) 2024
WangX; third_party/outfit_transformer/LICENSE). The thesis author added the text condition, the seed, the subset filter
(including the distractors), the run tag, the results file and the per-query detail file; the retrieval and Recall@K
are the upstream ones. The options, the settings listing, the input files, the data sets and the model are set up by
shared.py, which the four training and evaluation scripts share. For each test FITB question whose answer belongs to
a fine-grained category with 3,000 distractors (the first 3,000 items of the category in the test split, then in the
training split), the model ranks the distractors, with the answer in place of the last one when it is not among
them.

Run from inside a working copy of the model code: the parent folder holds fashionclip_data/ and
polyvore_data/polyvore_outfits/. Reads <exp_root>/cir_<variant>_<all|subset>_seed<seed>/ckpt.pt and appends one row to
<exp_root>/results_cir.csv (seed, variant, subset_tag, outfit_feat_name, run_tag, recall_at_1 ... recall_at_50),
writing the header first when the file is new. With --save-detail it also writes one row per query (rank, hits and
the ten best items) to --detail-file.

Usage (inside the working copy):
    python evaluate_cir.py --seed 1 --variant NewoutfitUrlTitle \\
        --outfit-feat-name encoded_NewoutfitUrlTitle_en_fashionClip.pkl --exp-root ../experiments \\
        --run-tag full_retrain [--subset-ids-path IDS] [--save-detail [--detail-file FILE]]
"""
import csv
import json
import os
from copy import deepcopy

import numpy as np
import torch
from tqdm import tqdm

import shared
import subset_filter
from dataset import UIUCPolyvoreRetrievalDataset

# The settings as module globals (device, dtype, model sizes); importing the config also seeds the generators and
# enables TF32. The evaluation draws no random numbers.
from config.cir_cond_hardneg import *  # noqa: E402,F401,F403
import config.cir_cond_hardneg as cfg


def distractor_pools(test_dat, train_dat, model, ctx) -> tuple[dict, dict]:
    """The distractor pools of the fine-grained categories: the IDs and the embeddings of the first 3,000 items of
    each category (test split first, then training split); categories with fewer items are left out."""
    distractors_id = dict()
    distractors_feats = dict()
    distractors_idSet = dict()
    for k, v in tqdm(test_dat.fg2ims.items()):
        if k not in distractors_id:
            distractors_id[k] = list()
            distractors_feats[k] = list()
            distractors_idSet[k] = set()
        for set_id, item_lst in v.items():
            for item_id in item_lst:
                if item_id not in distractors_idSet[k]:
                    distractors_idSet[k].add(item_id)
                    distractors_id[k].append(item_id)
                    distractors_feats[k].append(
                        test_dat.extract_emb({'item_id':item_id}, model, device, ctx, to_numpy=True)
                    )
                if len(distractors_id[k]) >= 3000:
                    break
            if len(distractors_id[k]) >= 3000:
                break
    for k, v in tqdm(train_dat.fg2ims.items()):
        if k not in distractors_id:
            break
        for set_id, item_lst in v.items():
            for item_id in item_lst:
                if item_id not in distractors_idSet[k]:
                    distractors_idSet[k].add(item_id)
                    distractors_id[k].append(item_id)
                    distractors_feats[k].append(
                        test_dat.extract_emb({'item_id':item_id}, model, device, ctx, to_numpy=True)
                    )
                if len(distractors_id[k]) >= 3000:
                    break
            if len(distractors_id[k]) >= 3000:
                break
    # keep only the fine-grained categories with 3,000 distractors
    distractors_id = {k:v for k, v in distractors_id.items() if len(v) >= 3000}
    distractors_feats = {k:v for k, v in distractors_feats.items() if len(v) >= 3000}
    distractors_id = {k:np.array(v) for k, v in distractors_id.items()}
    distractors_feats = {k:torch.tensor(np.concatenate(v)) for k, v in distractors_feats.items()}
    print(f'[{len(distractors_feats)}/{len(test_dat.fg2ims)}] fine-grained categories are selected.')
    return distractors_id, distractors_feats


def retrieval_top_k(
        logits: torch.tensor,
        distractors_feats: torch.tensor,
        distractors_id: np.ndarray,
        k: int
    ):
    score = torch.cosine_similarity(logits, distractors_feats)
    values, indices = torch.sort(score, descending=True)
    topIdx = distractors_id[indices.numpy()]
    return topIdx[:k]


def count_retrieval_hits(args, test_dat, model, ctx, distractors_id, distractors_feats, seed, variant, subset_tag,
                         exp_root) -> tuple:
    """Rank the answer of every FITB question whose category has a pool. Returns the number of questions, the K
    values, the hits at each K and the open detail file (None without --save-detail), which main() closes after
    the results."""
    count = 0
    k = [1, 3, 5, 10, 30, 50]
    correct = [0] * 6
    detail_writer = None
    detail_f = None
    if args.save_detail:
        if args.detail_file is None:
            args.detail_file = os.path.join(
                exp_root,
                f"detail_cir_{variant}_{subset_tag}_{args.run_tag}_seed{seed}.csv"
            )
        detail_f = open(args.detail_file, "w", newline="", encoding="utf-8")
        detail_writer = csv.writer(detail_f)
        detail_writer.writerow([
            "run_tag","seed","set_id","target_item_id","target_item_fg",
            "rank","hit@1","hit@3","hit@5","hit@10","hit@30","hit@50",
            "top10_ids"
        ])
    for outfits, is_correct, set_id in tqdm(test_dat.fitb_questions, desc='compute recall@topk'):
        target_item_id = outfits[np.where(is_correct)[0][0]]['items'][-1]['item_id']
        target_item_fg = test_dat.im2fg[target_item_id]
        if target_item_fg not in distractors_feats:
            continue

        partial_imgs, partial_txts, _ = test_dat.load_outfit({'items': outfits[0]['items'][:-1]})
        partial_imgs, partial_txts, mask = test_dat.pad_imgs_and_txts(partial_imgs, partial_txts)
        partial_imgs, partial_txts, mask = partial_imgs.to(device), partial_txts.to(device), mask.to(device)
        target_item_category = torch.tensor(test_dat.category_feats[target_item_id])
        target_item_category = target_item_category.to(device)
        outfit_txt = torch.tensor(test_dat.outfit_feats[set_id]).to(device)

        count += 1
        with torch.no_grad(), ctx:
            out = model(
                partial_imgs.unsqueeze(0), partial_txts.unsqueeze(0), mask.unsqueeze(0),
                positive_category=target_item_category.unsqueeze(0),
                outfit_txt=outfit_txt.unsqueeze(0)
            )
            logits = out['logits'].detach().cpu().float()
            cur_dist_id = deepcopy(distractors_id[target_item_fg])
            cur_dist_feats = deepcopy(distractors_feats[target_item_fg])
            if target_item_id not in cur_dist_id:
                cur_dist_id = np.concatenate([cur_dist_id[:-1], np.array([target_item_id])])
                cur_dist_feats = torch.cat([cur_dist_feats[:-1, :],
                                            test_dat.extract_emb({'item_id':target_item_id}, model, device, ctx,
                                                                 to_numpy=False).detach().cpu()], dim=0)
            topIdx = retrieval_top_k(logits, cur_dist_feats, cur_dist_id, k[-1])
            # the rank of the answer for the detail file, from the same scores and the same sort
            score = torch.cosine_similarity(logits, cur_dist_feats)
            values, indices = torch.sort(score, descending=True)
            sorted_ids = cur_dist_id[indices.numpy()]

            rank = int(np.where(sorted_ids == target_item_id)[0][0]) + 1
            hit1  = int(rank <= 1)
            hit3  = int(rank <= 3)
            hit5  = int(rank <= 5)
            hit10 = int(rank <= 10)
            hit30 = int(rank <= 30)
            hit50 = int(rank <= 50)

            if detail_writer is not None:
                top10 = topIdx[:10].tolist()
                detail_writer.writerow([
                    args.run_tag, seed, int(set_id), int(target_item_id), str(target_item_fg),
                    rank, hit1, hit3, hit5, hit10, hit30, hit50,
                    json.dumps(top10, ensure_ascii=False)
                ])

            for i, k_ in enumerate(k):
                if target_item_id in topIdx[:k_]:
                    correct[i] += 1
    return count, k, correct, detail_f


def main() -> None:
    """Evaluate one trained CIR model on the test split and append its row to results_cir.csv."""
    parser = shared.argument_parser("CIR evaluation of one trained model (run inside a working copy).",
                                    "folder with the model folder; results_cir.csv is appended here")
    parser.add_argument("--save-detail", action="store_true", help="also write one row per query")
    parser.add_argument("--detail-file", type=str, default=None,
                        help="default: <exp_root>/detail_cir_<variant>_<subset_tag>_<run_tag>_seed<seed>.csv")
    parser.add_argument("--run-tag", type=str, default="eval", help="label written to the results and detail rows")
    args = parser.parse_args()
    seed, variant, outfit_feat_name, exp_root = args.seed, args.variant, args.outfit_feat_name, args.exp_root
    subset_tag = shared.subset_tag(args.subset_ids_path)
    exp_dir, ctx, files = shared.start_evaluation("cir", args, cfg)

    # the training split only supplies distractors (its fg2ims), after those of the test split
    transform = shared.image_transform(img_size)
    train_dat = shared.split_dataset(UIUCPolyvoreRetrievalDataset, files, 'train', max_item_len, transform)
    test_dat = shared.split_dataset(UIUCPolyvoreRetrievalDataset, files, 'test', max_item_len, transform)
    print('data load complete')

    subset_ids = subset_filter.load_ids(args.subset_ids_path)
    subset_filter.apply(train_dat, subset_ids, filter_fg2ims=True)
    subset_filter.apply(test_dat, subset_ids, filter_fg2ims=True)

    model = shared.retrieval_model(cfg)
    ckpt_path = os.path.join(exp_dir, "ckpt.pt")
    print(f"Loading checkpoint from: {ckpt_path}")
    checkpoint = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(checkpoint['model'])
    model = model.to(device)
    print(f"Loaded checkpoint from {exp_dir}, best_acc: {checkpoint.get('best_acc', -1):.4f}, "
          f"epoch: {checkpoint['epoch']}")
    model.eval()

    distractors_id, distractors_feats = distractor_pools(test_dat, train_dat, model, ctx)
    count, k, correct, detail_f = count_retrieval_hits(args, test_dat, model, ctx, distractors_id, distractors_feats,
                                                       seed, variant, subset_tag, exp_root)

    recall =  [c / count for c in correct]
    recall_at_1, recall_at_3, recall_at_5, recall_at_10, recall_at_30, recall_at_50 = recall

    for k_, recall_ in zip(k, recall):
        print(f'Recall@top{k_}: {recall_*100:.4f}%')

    results_file = os.path.join(exp_root, "results_cir.csv")
    file_exists = os.path.exists(results_file)
    with open(results_file, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow([
                "seed", "variant", "subset_tag", "outfit_feat_name", "run_tag",
                "recall_at_1", "recall_at_3", "recall_at_5", "recall_at_10", "recall_at_30", "recall_at_50"
            ])
        writer.writerow([
            seed, variant, subset_tag, outfit_feat_name, args.run_tag,
            float(recall_at_1),
            float(recall_at_3),
            float(recall_at_5),
            float(recall_at_10),
            float(recall_at_30),
            float(recall_at_50),
        ])
    print(f"[CIR EVAL] results appended to {results_file}")

    if detail_f is not None:
        detail_f.close()
        print(f"[CIR {args.run_tag}] detail written to {args.detail_file}")


if __name__ == "__main__":
    main()
