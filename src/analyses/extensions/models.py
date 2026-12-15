"""Model wrappers shared by the extension analyses: FashionCLIP text features (counterfactual, outfit_generation) and
the CIR dataset and model classes of a working copy of the model code (reliability, outfit_generation)."""
from __future__ import annotations

import sys
from contextlib import nullcontext
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # src/
from analyses.shared import prepared_features  # noqa: E402
from common import model_copy  # noqa: E402
from common import paths  # noqa: E402


class FashionClipText:
    """FashionCLIP text features as fashion-clip 0.2.2 computes them (encode_text, batch size 16)."""

    def __init__(self, model_dir: Path):
        import torch
        from transformers import CLIPModel, CLIPProcessor
        self.torch = torch
        self.model = CLIPModel.from_pretrained(model_dir, local_files_only=True).eval()
        self.processor = CLIPProcessor.from_pretrained(model_dir, local_files_only=True)

    def encode(self, texts: list[str], batch_size: int = 16) -> np.ndarray:
        out = []
        with self.torch.no_grad():
            for i in range(0, len(texts), batch_size):
                batch = self.processor(text=texts[i:i + batch_size], return_tensors="pt", max_length=77,
                                       padding="max_length", truncation=True)
                out.extend(self.model.get_text_features(**batch).numpy())
        return np.stack(out).astype(np.float32)


class Evaluator:
    """The CIR dataset and model classes from the evaluation working copy of the model code (the CP decoder is the only
    change, as for the full run), with the run's precision: the config's dtype as CUDA autocast, float32 on the CPU."""

    def __init__(self, work: model_copy.TemporaryCopy, device: str):
        """work: the evaluation working copy, model_copy.temporary_copy(..., training=False, cpu=device == "cpu")."""
        with model_copy.importing_from(work.src, work.folder):
            import torch
            import torchvision
            from dataset import UIUCPolyvoreRetrievalDataset
            from outfit_transformer import LinearImageEncoder, LinearTextEncoder, OutfitTransformerRetrieval
            import config.cir_cond_hardneg as cfg
        self.torch, self.cfg, self.device, self.work = torch, cfg, device, work.folder
        self.dataset_class = UIUCPolyvoreRetrievalDataset
        ptdtype = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[cfg.dtype]
        self.ctx = nullcontext() if device == "cpu" else torch.amp.autocast(device_type="cuda", dtype=ptdtype)
        self.precision = "float32" if device == "cpu" else f"{cfg.dtype} autocast"
        normalize = torchvision.transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        self.transform = torchvision.transforms.Compose([  # the dataset's image transform; the features are precomputed
            torchvision.transforms.Resize((cfg.img_size, cfg.img_size)), torchvision.transforms.ToTensor(), normalize])
        self.make_model = lambda: OutfitTransformerRetrieval(
            img_encoder=LinearImageEncoder(img_inp_size=cfg.img_inp_size, img_emb_size=cfg.img_emb_size),
            text_encoder=LinearTextEncoder(txt_inp_size=cfg.txt_inp_size, txt_emb_size=cfg.txt_emb_size),
            outfit_txt_encoder=LinearTextEncoder(txt_inp_size=cfg.outfit_txt_inp_size,
                                                 txt_emb_size=cfg.txt_emb_size + cfg.img_emb_size),
            nhead=cfg.nhead, num_layers=cfg.num_layers, margin=cfg.margin, target_item_info="category",
            use_outfit_txt=cfg.use_outfit_txt)

    def datasets(self, outfit_feature: str, splits: tuple[str, ...] = ("train", "test")):
        features = prepared_features()
        common = dict(datadir=str(self.work / model_copy.POLYVORE_DATA),
                      txt_feat_path=str(features / paths.TEXT_FEATURES),
                      img_feat_path=str(features / paths.IMAGE_FEATURES),
                      category_feat_path=str(features / paths.CATEGORY_FEATURES),
                      outfit_feat_path=str(features / outfit_feature), polyvore_split="disjoint",
                      max_item_len=self.cfg.max_item_len, transform=self.transform, sample_hard_negative=False)
        return tuple(self.dataset_class(split=split, **common) for split in splits)
