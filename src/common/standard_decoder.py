"""The decoder layer of the compatibility-prediction (CP) model.

src/training/model/outfit_transformer.py builds the CP decoder from DecoderLayerWithCrossAttn, a class that the
published model code does not define (its import is commented out). The same file keeps the standard layer,
commented out, with the same constructor arguments:

    decoder_layer = nn.TransformerDecoderLayer(
        d_model=img_emb_size+txt_emb_size, nhead=nhead, batch_first=True, dropout=dropout)

Every training and evaluation run uses this standard layer: common/model_copy.py switches the constructor in every
working copy of the model code (apply_standard_decoder). The repository file is never modified.
"""
from __future__ import annotations

PUBLISHED_CONSTRUCTOR = "decoder_layer = DecoderLayerWithCrossAttn("
STANDARD_CONSTRUCTOR = "decoder_layer = nn.TransformerDecoderLayer("
LABEL = "standard decoder layer (torch.nn.TransformerDecoderLayer)"
MANIFEST = {
    "implementation": "torch.nn.TransformerDecoderLayer inside torch.nn.TransformerDecoder",
    "label": LABEL,
    "constructor_arguments": "d_model=img_emb_size+txt_emb_size, nhead=nhead, batch_first=True, dropout=dropout",
    "replaces": "DecoderLayerWithCrossAttn, which the published model code does not define",
    "repository_files_modified": False,
}
