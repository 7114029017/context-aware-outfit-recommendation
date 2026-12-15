"""Compatibility-prediction (CP) training of the outfit transformer: one text condition, one seed, 100 epochs.

Adapted from train_cp.py of WangXin93/text-conditioned-outfit-recommendation (MIT License, Copyright (c) 2024 WangX;
third_party/outfit_transformer/LICENSE). The thesis author added the text condition (--variant, --outfit-feat-name),
the seed, the subset filter, the output naming and the input locations; the training loop is the upstream one.
The options, the seeding, the log, the input files, the data loaders, the model and the optimizer are set up by
shared.py, which the four training and evaluation scripts share.

Run from inside a working copy of the model code, which the unit scripts of src/training assemble: the parent folder
holds fashionclip_data/ (the eight feature files) and polyvore_data/polyvore_outfits/ (Polyvore Outfits). The
settings come from config/cp_cond_hardneg.py (config/base_config.py): 100 epochs, batch size 50, learning rate 5e-5,
float16 autocast, hard negatives from epoch 40.

Writes <exp_root>/cp_<variant>_<all|subset>_seed<seed>/: ckpt.pt (the epoch with the best validation FITB accuracy),
ckpt_<epoch>.pt (every epoch) and log.txt.

Usage (inside the working copy):
    python train_cp.py --seed 1 --variant NewoutfitUrlTitle \\
        --outfit-feat-name encoded_NewoutfitUrlTitle_en_fashionClip.pkl --exp-root ../experiments \\
        [--subset-ids-path IDS]
"""
import os
import time

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

import shared
from dataset import UIUCPolyvorePredictionDataset

# The settings as module globals (the training loop below uses them by name). Importing the config also seeds the
# random generators and enables TF32; set_seed() below then seeds them again with the run's seed, so the config import
# must stay before it.
from config.cp_cond_hardneg import *  # noqa: E402,F401,F403
import config.cp_cond_hardneg as cfg


def main() -> None:
    """Train the CP model of one unit: the setup from shared.py, then the epochs, each with its validation and its
    checkpoints."""
    parser = shared.argument_parser("CP training of the outfit transformer (run inside a working copy).",
                                    "folder for the output folder")
    args = parser.parse_args()
    shared.set_seed(args.seed)

    # output folder, log, subset and settings
    out_dir, logger, subset_ids = shared.start_training_log('cp', args)
    for line in shared.settings_lines(cfg):
        logger.info(line)

    # float16 autocast; the GradScaler of shared.prepare_training() is enabled for float16
    ctx = shared.autocast_context(device_type, dtype)

    # inputs: the working copy's parent folder holds the features and the Polyvore data
    files = shared.input_files(args.outfit_feat_name)
    shared.log_training_inputs(logger, args, files)
    shared.check_input_files(files)

    # data
    train_dat, train_loader, valid_dat, valid_loader = shared.training_data(UIUCPolyvorePredictionDataset, files,
                                                                            subset_ids, logger, cfg)
    logger.info(f"[subset] final train size = {len(train_dat)}, valid size = {len(valid_dat)}")

    # model; building it draws the initial weights from the seeded generator
    if init_from != 'scratch':
        raise SystemExit(f"Only training from scratch is supported (config init_from = {init_from!r})")
    best_acc = -1
    start_epoch = 0
    model = shared.prediction_model(cfg)
    logger.info("Initializing a new model from scratch")
    model = model.to(device)
    model, scaler, optimizer, scheduler = shared.prepare_training(model, cfg, logger)

    print(f"model parameters on: {next(model.parameters()).device}")

    # training: one validation (CP AUC and FITB accuracy) after every epoch; the best FITB accuracy is kept as ckpt.pt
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
        for iter_num, (outfit_txt,
                       imgs, txts, mask,
                       negative_imgs, negative_txts, negative_mask,
                       hard_negative_imgs, hard_negative_txts, hard_negative_mask) in enumerate(train_loader, start=1):

            imgs, txts, mask = imgs.to(device), txts.to(device), mask.to(device)
            negative_imgs, negative_txts, negative_mask = \
            negative_imgs.to(device), negative_txts.to(device), negative_mask.to(device)
            outfit_txt = outfit_txt.to(device)
            with ctx:
                if epoch >= hard_negatives_start_epoch:
                    hard_negative_imgs, hard_negative_txts, hard_negative_mask = \
                        hard_negative_imgs.to(device), hard_negative_txts.to(device), hard_negative_mask.to(device)
                    out_hard_neg = model.forward(
                        hard_negative_imgs, hard_negative_txts, hard_negative_mask,
                        outfit_txt=outfit_txt,
                        target=torch.zeros((hard_negative_mask.shape[0], 1)).to(device)
                    )
                out = model.forward(
                    imgs, txts, mask,
                    outfit_txt=outfit_txt,
                    target=torch.ones((imgs.shape[0], 1)).to(device)
                )
                out_neg = model.forward(
                    negative_imgs, negative_txts, negative_mask,
                    outfit_txt=outfit_txt,
                    target=torch.zeros((negative_imgs.shape[0], 1)).to(device)
                )
            loss = out['loss'] + out_neg['loss']
            if epoch >= hard_negatives_start_epoch:
                loss += out_hard_neg['loss']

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

            # CP AUC on the validation compatibility questions (printed only)
            target_lst = []
            output_lst = []
            for outfit, target, set_id in tqdm(valid_dat.compatibility_questions):
                outfit_txt = torch.tensor(valid_dat.outfit_feats[set_id]).to(device)
                imgs, txts = valid_dat.load_outfit(outfit)[:2]
                imgs, txts, mask = valid_dat.pad_imgs_and_txts(imgs, txts)
                imgs, txts, mask = imgs.to(device), txts.to(device), mask.to(device)
                with torch.no_grad(), ctx:
                    output = model(imgs.unsqueeze(0), txts.unsqueeze(0), mask.unsqueeze(0),
                                   outfit_txt=outfit_txt.unsqueeze(0))
                output_lst.append(output['logits'].item())
                target_lst.append(target)
            output_lst = np.array(output_lst)
            target_lst = np.array(target_lst)
            auc = roc_auc_score(target_lst, output_lst)
            print(f'AUC: {auc:.3f}')

            # FITB accuracy on the validation questions (selects the best checkpoint)
            n_questions = 0
            correct = 0
            for outfits, is_correct, set_id in tqdm(valid_dat.fitb_questions, desc="compute FITB"):
                answer_score = []
                outfit_txt = torch.tensor(valid_dat.outfit_feats[set_id]).to(device)
                for outfit in outfits:
                    imgs, txts = valid_dat.load_outfit(outfit)[:2]
                    imgs, txts, mask = valid_dat.pad_imgs_and_txts(imgs, txts)
                    imgs, txts, mask = imgs.to(device), txts.to(device), mask.to(device)
                    with torch.no_grad(), ctx:
                        output = model(imgs.unsqueeze(0), txts.unsqueeze(0), mask.unsqueeze(0),
                                       outfit_txt=outfit_txt.unsqueeze(0))
                    answer_score.append(output['logits'].item())
                answer_score = np.array(answer_score)
                correct += is_correct[np.argmax(answer_score)]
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


if __name__ == "__main__":
    main()
