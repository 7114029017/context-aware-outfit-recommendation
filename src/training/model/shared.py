"""What the four training and evaluation scripts of the outfit transformer (train_cp.py, train_cir.py, evaluate_cp.py,
evaluate_cir.py) share: their options, the seeding, the model folder, the log of a training, the settings listing, the
input files, the start of an evaluation, the data sets and loaders, the two models and the optimizer of a training.
Its code was moved out of those four scripts, which are adapted from WangXin93/text-conditioned-outfit-recommendation
(MIT License, Copyright (c) 2024 WangX; third_party/outfit_transformer/LICENSE).

It runs where the scripts run, inside a working copy of the model code (src/common/model_copy.py copies every file of
this folder there), and they import it as a top-level module, as they import the upstream dataset.py and utils.py.
The training and evaluation loops stay in the scripts, unchanged: the order of their statements decides the random
numbers and the floating-point results. This module never imports the config package, because importing it seeds the
random generators; each script imports it where that seeding belongs and passes the module in (cfg). Its log lines
name the calling script (stacklevel=2), as they did when the scripts wrote them.
"""
import argparse
import inspect
import os
import random
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.optim as optim
import torchvision
from torch.utils.data import DataLoader

import subset_filter
from outfit_transformer import (LinearImageEncoder, LinearTextEncoder, OutfitTransformerPrediction,
                                OutfitTransformerRetrieval)
from utils import set_logger

# the title columns of the text conditions (the choices of --variant)
VARIANT_COLUMNS = ["outfitUrlTitle", "NewoutfitUrlTitle", "no_weather", "no_occasion", "no_style"]


def argument_parser(description: str, exp_root_help: str) -> argparse.ArgumentParser:
    """The options of one trained model that every script takes: --seed, --subset-ids-path, --variant,
    --outfit-feat-name and --exp-root (exp_root_help says what the script does there)."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--subset-ids-path", type=str, default=None,
                        help="text file with one set_id per line; only these outfits are used (default: the whole "
                             "split)")
    parser.add_argument("--variant", type=str, default="outfitUrlTitle", choices=VARIANT_COLUMNS,
                        help="text condition, used in the model folder name")
    parser.add_argument("--outfit-feat-name", type=str, default="encoded_outfitUrlTitle_en_fashionClip.pkl",
                        help="outfit text feature file in fashionclip_data/")
    parser.add_argument("--exp-root", type=str, default="./experiments", help=exp_root_help)
    return parser


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch (CPU and CUDA) with the run's seed and make cuDNN deterministic."""
    print(f"==== random seed {seed} ====")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def subset_tag(subset_ids_path) -> str:
    """The word for the outfits a model uses, in its folder name and in the results rows: subset with
    --subset-ids-path, all without."""
    return "subset" if subset_ids_path else "all"


def model_folder(task: str, args) -> str:
    """<exp_root>/<task>_<variant>_<all|subset>_seed<seed> of the options: where the training of a task (cp or cir)
    writes its checkpoints and log, and where the evaluation reads ckpt.pt."""
    return os.path.join(args.exp_root, f"{task}_{args.variant}_{subset_tag(args.subset_ids_path)}_seed{args.seed}")


def start_training_log(task: str, args):
    """Create the training's model folder and its logger (the console and <folder>/log.txt), and read the subset
    file. Returns the folder, the logger and the subset's set IDs (None for the whole split)."""
    out_dir = Path(model_folder(task, args))
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = set_logger(out_dir)
    logger.info(f"Logging to {out_dir}", stacklevel=2)
    subset_ids = subset_filter.load_ids(args.subset_ids_path)
    if subset_ids is not None:
        logger.info(f"[subset] subset_ids_path={args.subset_ids_path}, n_ids={len(subset_ids)}", stacklevel=2)
    else:
        logger.info("[subset] no subset filter (whole split)", stacklevel=2)
    return out_dir, logger, subset_ids


def settings_lines(cfg) -> list[str]:
    """One line per setting of the config module, name and value, in name order; the modules and classes it imports
    are left out."""
    values = cfg.__dict__
    return ['{:<40}{:<40}'.format(x, repr(values.get(x))) for x in dir(cfg)
            if not (x.startswith('__') or inspect.ismodule(values.get(x)) or isinstance(values.get(x), type))]


def autocast_context(device_type: str, dtype: str):
    """The autocast context of the settings: none on the CPU, else autocast to dtype (float16 in the config)."""
    ptdtype = {'float32': torch.float32, 'bfloat16': torch.bfloat16, 'float16': torch.float16}[dtype]
    return nullcontext() if device_type == 'cpu' else torch.amp.autocast(device_type=device_type, dtype=ptdtype)


@dataclass
class InputFiles:
    """The inputs in the working copy's parent folder: the Polyvore folder and split (the dataset reads
    <datadir>/polyvore_outfits/<split>/) and the four feature files of fashionclip_data/."""
    datadir: str
    split: str
    img_feat_path: str
    txt_feat_path: str
    category_feat_path: str
    outfit_feat_path: str


def input_files(outfit_feat_name: str) -> InputFiles:
    """The input files of a script that runs in the working copy (its working directory)."""
    parent_dir = os.path.dirname(os.getcwd())
    feat_dir = os.path.join(parent_dir, 'fashionclip_data')
    return InputFiles(datadir=os.path.join(parent_dir, 'polyvore_data'), split='disjoint',
                      img_feat_path=os.path.join(feat_dir, 'img_feats_fashionClip.pkl'),
                      txt_feat_path=os.path.join(feat_dir,
                                                 'encoded_title_description_distiluse-base-multilingual-cased-v2.pkl'),
                      category_feat_path=os.path.join(feat_dir,
                                                      'encoded_category_distiluse-base-multilingual-cased-v2.pkl'),
                      outfit_feat_path=os.path.join(feat_dir, outfit_feat_name))


def log_training_inputs(logger, args, files: InputFiles) -> None:
    """The training's condition and outfit feature file, one [exp] line each."""
    for name, value in (("variant", args.variant), ("seed", args.seed), ("exp_root", args.exp_root),
                        ("subset_ids_path", args.subset_ids_path), ("outfit_feat_name", args.outfit_feat_name),
                        ("outfit_feat_path", files.outfit_feat_path)):
        logger.info(f"[exp] {name}={value}", stacklevel=2)


def check_input_files(files: InputFiles) -> None:
    """Stop when the Polyvore split folder or the image, item text or outfit feature file is missing."""
    split_dir = os.path.join(files.datadir, 'polyvore_outfits', files.split)
    if not os.path.isdir(split_dir):
        raise SystemExit(f"Polyvore split folder not found: {split_dir}")
    for f in (files.img_feat_path, files.txt_feat_path, files.outfit_feat_path):
        if not os.path.exists(f):
            raise SystemExit(f"Feature file not found: {f}")


def start_evaluation(task: str, args, cfg):
    """The start of the evaluation of one model of a task (cp or cir): print its model folder and the settings, set
    up the autocast context and check the input files. Returns the model folder, the context and the input files."""
    exp_dir = model_folder(task, args)
    tag = subset_tag(args.subset_ids_path)
    print(f"[{task.upper()} EVAL] seed={args.seed}, variant={args.variant}, subset_tag={tag}, exp_dir={exp_dir}")
    for line in settings_lines(cfg):
        print(line)
    ctx = autocast_context(cfg.device_type, cfg.dtype)
    # inputs: the working copy's parent folder holds the features and the Polyvore data
    files = input_files(args.outfit_feat_name)
    print(f"[eval-{task}] outfit_feat_path={files.outfit_feat_path}, subset_ids_path={args.subset_ids_path}")
    check_input_files(files)
    return exp_dir, ctx, files


def image_transform(img_size: int):
    """The image transform of the data sets: resize to img_size, then ImageNet normalisation."""
    normalize = torchvision.transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                                 std=[0.229, 0.224, 0.225])
    return torchvision.transforms.Compose([
        torchvision.transforms.Resize((img_size, img_size)),
        torchvision.transforms.ToTensor(),
        normalize
    ])


def split_dataset(dataset_class, files: InputFiles, split: str, max_item_len: int, transform):
    """One split (train, valid or test) as a data set of dataset_class (the upstream prediction or retrieval set),
    without hard negatives."""
    return dataset_class(
        datadir=files.datadir,
        txt_feat_path=files.txt_feat_path,
        img_feat_path=files.img_feat_path,
        category_feat_path=files.category_feat_path,
        outfit_feat_path=files.outfit_feat_path,
        polyvore_split=files.split,
        split=split,
        max_item_len=max_item_len,
        transform=transform,
        sample_hard_negative=False
    )


def training_data(dataset_class, files: InputFiles, subset_ids, logger, cfg):
    """The training and validation sets restricted to subset_ids, and their loaders (the training loader shuffles).
    Returns the training set, its loader, the validation set and its loader."""
    transform = image_transform(cfg.img_size)
    train_dat = split_dataset(dataset_class, files, 'train', cfg.max_item_len, transform)
    train_dat = subset_filter.apply(train_dat, subset_ids, logger=logger)
    train_loader = DataLoader(train_dat, cfg.batch_size, shuffle=True, num_workers=cfg.num_workers)
    valid_dat = split_dataset(dataset_class, files, 'valid', cfg.max_item_len, transform)
    valid_dat = subset_filter.apply(valid_dat, subset_ids, logger=logger)
    valid_loader = DataLoader(valid_dat, cfg.batch_size, shuffle=False, num_workers=cfg.num_workers)
    logger.info("Load data complete", stacklevel=2)
    return train_dat, train_loader, valid_dat, valid_loader


def build_model(model_class, cfg, **extra):
    """A model of model_class with the encoders and sizes of the settings and the extra arguments; building it draws
    the initial weights from the seeded generator: the image, item text and outfit text encoders first, then the
    model's own layers."""
    return model_class(
        img_encoder=LinearImageEncoder(img_inp_size=cfg.img_inp_size, img_emb_size=cfg.img_emb_size),
        text_encoder=LinearTextEncoder(txt_inp_size=cfg.txt_inp_size, txt_emb_size=cfg.txt_emb_size),
        outfit_txt_encoder=LinearTextEncoder(txt_inp_size=cfg.outfit_txt_inp_size,
                                             txt_emb_size=cfg.txt_emb_size+cfg.img_emb_size)
        if cfg.use_outfit_txt else None,
        nhead=cfg.nhead,
        num_layers=cfg.num_layers,
        use_outfit_txt=cfg.use_outfit_txt,
        **extra,
    )


def prediction_model(cfg) -> OutfitTransformerPrediction:
    """The CP model of the settings."""
    return build_model(OutfitTransformerPrediction, cfg)


def retrieval_model(cfg) -> OutfitTransformerRetrieval:
    """The CIR model of the settings, with the target item given by its category."""
    return build_model(OutfitTransformerRetrieval, cfg, margin=cfg.margin, target_item_info='category')


def prepare_training(model, cfg, logger):
    """The gradient scaler (a no-op unless float16), the Adam optimizer and the scheduler that halves the learning
    rate each time the training loop steps it (every 10 epochs) of a model already on its device, and the compiled
    model when the settings ask for it. Returns the model, the scaler, the optimizer and the scheduler."""
    scaler = torch.cuda.amp.GradScaler(enabled=(cfg.dtype == 'float16'))
    optimizer = optim.Adam(model.parameters(), lr=cfg.learning_rate)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 1.0, gamma=0.5)
    if cfg.compile_model:
        logger.info("compiling the model ...", stacklevel=2)
        model = torch.compile(model)
    return model, scaler, optimizer, scheduler
