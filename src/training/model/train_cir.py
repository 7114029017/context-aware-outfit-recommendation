"""Complementary-item retrieval (CIR) training of the outfit transformer: one text condition, one seed, 100 epochs,
initialised from the CP checkpoint of the same condition and seed.

Adapted from train_cir.py of WangXin93/text-conditioned-outfit-recommendation (MIT License, Copyright (c) 2024 WangX;
third_party/outfit_transformer/LICENSE). The thesis author added the text condition (--variant, --outfit-feat-name),
the seed argument, the subset filter, the output naming and the input locations, and copies the CP weights by name and
shape (the upstream code loads the whole CP state dict); the training loop is the upstream one.
The options, the seeding, the log, the input files, the data loaders, the model and the optimizer are set up by
shared.py, which the four training and evaluation scripts share.

Run from inside a working copy of the model code, which the unit scripts of src/training assemble: the parent folder
holds fashionclip_data/ and polyvore_data/polyvore_outfits/. The settings come from config/cir_cond_hardneg.py
(config/base_config.py): 100 epochs, batch size 50, learning rate 5e-5, ranking margin 0.3, float16 autocast, hard
negatives from epoch 40. The CP weights are copied into every layer of the CIR model with the same name and shape.

Writes <exp_root>/cir_<variant>_<all|subset>_seed<seed>/: ckpt.pt (the epoch with the best validation FITB accuracy),
ckpt_<epoch>.pt (every epoch) and log.txt. The validation Recall@10/30/50 after every epoch is logged only.

Usage (inside the working copy):
    python train_cir.py --seed 1 --variant NewoutfitUrlTitle \\
        --outfit-feat-name encoded_NewoutfitUrlTitle_en_fashionClip.pkl --exp-root ../experiments \\
        --pretrained-cp-ckpt ../experiments/cp_NewoutfitUrlTitle_all_seed1/ckpt.pt [--subset-ids-path IDS]
"""
import os
import time
from copy import deepcopy

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

import shared
from dataset import UIUCPolyvoreRetrievalDataset

parser = shared.argument_parser("CIR training of the outfit transformer (run inside a working copy).",
                                "folder for the output folder")
parser.add_argument("--pretrained-cp-ckpt", type=str, default=None,
                    help="CP checkpoint to start from "
                         "(default: <exp_root>/cp_<variant>_<all|subset>_seed<seed>/ckpt.pt)")
args = parser.parse_args()
shared.set_seed(args.seed)

# The settings as module globals (the training loop below uses them by name). Importing the config also seeds the
# random generators again (torch 1337, random 1338, numpy 1339) and enables TF32. It comes after set_seed() here, so
# those are the seeds this training starts from, whatever --seed says; --seed names the output and selects the CP
# checkpoint.
from config.cir_cond_hardneg import *  # noqa: E402,F401,F403
import config.cir_cond_hardneg as cfg  # noqa: E402

# output folder, log, subset and settings
out_dir, logger, subset_ids = shared.start_training_log('cir', args)
for line in shared.settings_lines(cfg):
    print(line)

# float16 autocast; the GradScaler of shared.prepare_training() is enabled for float16
ctx = shared.autocast_context(device_type, dtype)

# inputs: the working copy's parent folder holds the features and the Polyvore data
files = shared.input_files(args.outfit_feat_name)
shared.log_training_inputs(logger, args, files)
shared.check_input_files(files)

# data
train_dat, train_loader, valid_dat, valid_loader = shared.training_data(UIUCPolyvoreRetrievalDataset, files,
                                                                        subset_ids, logger, cfg)

if args.pretrained_cp_ckpt is not None:
    pretrained_cp_model = args.pretrained_cp_ckpt
else:
    pretrained_cp_model = os.path.join(shared.model_folder('cp', args), "ckpt.pt")
logger.info(f"CP checkpoint to start from: {pretrained_cp_model}")
if not os.path.exists(pretrained_cp_model):
    raise SystemExit(f"CP checkpoint not found: {pretrained_cp_model}")

# model; building it draws the initial weights from the seeded generator
if init_from != 'scratch':
    raise SystemExit(f"Only training from scratch is supported (config init_from = {init_from!r})")
best_acc = -1
start_epoch = 0
model = shared.retrieval_model(cfg)
logger.info("Initializing a new model from scratch")

# copy every CP weight whose name and shape exist in the CIR model; the other layers keep their initial weights
logger.info(f"Loading pretrained CP model from: {pretrained_cp_model}")
cp_checkpoint = torch.load(pretrained_cp_model, map_location='cpu', weights_only=False)
pretrained_dict = cp_checkpoint['model']
model_dict = model.state_dict()
filtered_dict = {k: v for k, v in pretrained_dict.items()
                 if k in model_dict and v.shape == model_dict[k].shape}
skipped_layers = [k for k in pretrained_dict.keys() if k not in filtered_dict]
if len(skipped_layers) > 0:
    print(f"skipped {len(skipped_layers)} CP layer(s) whose name or shape differs (e.g. {skipped_layers[:3]})")
model_dict.update(filtered_dict)
model.load_state_dict(model_dict)
print(f"loaded {len(filtered_dict)} CP layer(s)")

model = model.to(device)
model, scaler, optimizer, scheduler = shared.prepare_training(model, cfg, logger)

# training: one validation (FITB accuracy, Recall@K) after every epoch; the best FITB accuracy is kept as ckpt.pt
t0 = time.time()
for epoch in range(start_epoch+1, epochs+1):
    # train one epoch
    model.train()
    if epoch >= hard_negatives_start_epoch:
        train_loader.dataset.sample_hard_negative = True
        logger.info('Sampling hard negatives')
    else:
        train_loader.dataset.sample_hard_negative = False
        logger.info('Not sampling hard negatives')
    for iter_num, (partial_imgs,
                   partial_txts,
                   mask,
                   positive_img,
                   positive_txt,
                   positive_category,
                   negative_imgs,
                   negative_txts,
                   hard_negative_imgs,
                   hard_negative_txts,
                   outfit_txt) in enumerate(train_loader, start=1):

        partial_imgs, partial_txts, mask = partial_imgs.to(device), partial_txts.to(device), mask.to(device)
        positive_img, positive_txt = positive_img.to(device), positive_txt.to(device)
        positive_category = positive_category.to(device)
        negative_imgs, negative_txts = negative_imgs.to(device), negative_txts.to(device)
        outfit_txt = outfit_txt.to(device)
        with ctx:
            if epoch >= hard_negatives_start_epoch:
                hard_negative_imgs, hard_negative_txts = hard_negative_imgs.to(device), hard_negative_txts.to(device)
                out = model.forward(
                    partial_imgs, partial_txts, mask,
                    positive_img, positive_txt, positive_category,
                    negative_imgs, negative_txts,
                    hard_negative_imgs, hard_negative_txts,
                    outfit_txt=outfit_txt
                )
            else:
                out = model.forward(
                    partial_imgs, partial_txts, mask,
                    positive_img, positive_txt, positive_category,
                    negative_imgs, negative_txts,
                    outfit_txt=outfit_txt
                )
        loss = out['loss']

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad()

        t1 = time.time()
        dt = t1 - t0
        t0 = t1
        if iter_num % log_interval_steps == 0 or iter_num == 1:
            logger.info(f"epoch [{epoch: 3}/{epochs}] "
                        f"iter {iter_num: 5} [{iter_num*batch_size: 6}/{len(train_dat)}]: "
                        f"lr {scheduler.get_last_lr()[0]:.4e} "
                        f"loss {loss.item():.4f}, "
                        f"time {dt*1000:.2f}ms")

    # decay the learning rate every 10 epochs
    if epoch % 10 == 0:
        scheduler.step()

    if epoch % eval_interval_epochs == 0:
        # evaluate model
        model.eval()

        # FITB accuracy on the validation questions (selects the best checkpoint)
        n_questions = 0
        correct = 0

        for outfits, is_correct, set_id in tqdm(valid_loader.dataset.fitb_questions, desc="compute FITB"):
            partial_imgs, partial_txts, _ = valid_loader.dataset.load_outfit({'items': outfits[0]['items'][:-1]})
            partial_imgs, partial_txts, mask = valid_loader.dataset.pad_imgs_and_txts(partial_imgs, partial_txts)

            ans_imgs = []
            ans_txts = []
            ans_categories = []
            for outfit in outfits:
                ans_img, ans_txt, ans_category = valid_loader.dataset.load_item(outfit['items'][-1])
                ans_imgs.append(ans_img)
                ans_txts.append(ans_txt)
                ans_categories.append(ans_category)
            ans_imgs = torch.stack(ans_imgs).to(device)
            ans_txts = torch.stack(ans_txts).to(device)
            ans_categories = torch.stack(ans_categories).to(device)

            correct_ind = np.where(is_correct)[0][0]
            positive_txt = ans_txts[correct_ind]
            positive_category = ans_categories[correct_ind]

            positive_txt = positive_txt.to(device)
            positive_category = positive_category.to(device)
            partial_imgs, partial_txts, mask = partial_imgs.to(device), partial_txts.to(device), mask.to(device)

            outfit_txt = torch.tensor(valid_dat.outfit_feats[set_id]).to(device)

            with torch.no_grad():
                with ctx:
                    out = model(
                        partial_imgs.unsqueeze(0), partial_txts.unsqueeze(0), mask.unsqueeze(0),
                        positive_category=positive_category.unsqueeze(0),
                        outfit_txt=outfit_txt.unsqueeze(0)
                    )
                    ans_imgs_emb = model.img_encoder(ans_imgs)
                    ans_txts_emb = model.text_encoder(ans_txts)
                    ans_emb = torch.cat([ans_imgs_emb, ans_txts_emb], dim=-1)
                    dist = F.cosine_similarity(out['logits'], ans_emb, dim=-1)
                    ans = torch.argmax(dist)

            if is_correct[ans]:
                correct += 1
            n_questions += 1

        acc = correct / n_questions

        logger.info(f'FITB ACC: {acc:.4f}')

        if acc > best_acc:
            best_acc = acc
            checkpoint = {
                'model': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'scaler': scaler.state_dict(),
                'best_acc': best_acc,
                'epoch': epoch
            }
            logger.info(f"saving best checkpoint to {out_dir}")
            torch.save(checkpoint, os.path.join(out_dir, f'ckpt.pt'))

        if always_save_checkpoint:
            checkpoint = {
                'model': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'scaler': scaler.state_dict(),
                'best_acc': best_acc,
                'epoch': epoch
            }
            logger.info(f"saving current epoch checkpoint to {out_dir}")
            torch.save(checkpoint, os.path.join(out_dir, f'ckpt_{epoch}.pt'))

        # Recall@10/30/50 on the validation questions (logged only): the distractors of each fine-grained category
        # are its first 3,000 items, taken from the validation split and then from the training split
        distractors_id = dict()
        distractors_feats = dict()
        distractors_idSet = dict()
        for k, v in tqdm(valid_dat.fg2ims.items()):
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
                            valid_dat.extract_emb({'item_id':item_id}, model, device, ctx, to_numpy=True)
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
                            valid_dat.extract_emb({'item_id':item_id}, model, device, ctx, to_numpy=True)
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
        logger.info(f'[{len(distractors_feats)}/{len(valid_dat.fg2ims)}] fine-grained categories are selected.')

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

        count = 0
        k = [10, 30, 50]
        correct = [0] * 3
        for outfits, is_correct, set_id in tqdm(valid_dat.fitb_questions, desc='compute recall@topk'):
            target_item_id = outfits[np.where(is_correct)[0][0]]['items'][-1]['item_id']
            target_item_fg = valid_dat.im2fg[target_item_id]
            if target_item_fg not in distractors_feats:
                continue

            partial_imgs, partial_txts, _ = valid_dat.load_outfit({'items': outfits[0]['items'][:-1]})
            partial_imgs, partial_txts, mask = valid_dat.pad_imgs_and_txts(partial_imgs, partial_txts)
            partial_imgs, partial_txts, mask = partial_imgs.to(device), partial_txts.to(device), mask.to(device)
            target_item_category = torch.tensor(valid_dat.category_feats[target_item_id])
            target_item_category = target_item_category.to(device)
            outfit_txt = torch.tensor(valid_dat.outfit_feats[set_id])
            outfit_txt = outfit_txt.to(device)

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
                                                valid_dat.extract_emb({'item_id':target_item_id}, model, device, ctx, to_numpy=False).detach().cpu()], dim=0)
                topIdx = retrieval_top_k(logits, cur_dist_feats, cur_dist_id, k[-1])
                for i, k_ in enumerate(k):
                    if target_item_id in topIdx[:k_]:
                        correct[i] += 1

        recall =  [c / count for c in correct]
        for k_, recall_ in zip(k, recall):
            logger.info(f'Recall@top{k_}: {recall_*100:.4f}%')
