# src/encoders/text_encoder_mt5.py
import torch
from torch import nn
from transformers import MT5Tokenizer, MT5EncoderModel


class MT5TextEncoder(nn.Module):
    """
    Wrapper around mT5 encoder (encoder-only) for text embedding extraction.
    """

    def __init__(self, model_name="google/mt5-base"):
        super().__init__()
        self.tokenizer = MT5Tokenizer.from_pretrained(model_name)
        # ✅ Use the encoder-only model
        self.model = MT5EncoderModel.from_pretrained(model_name)

    def forward(self, texts):
        """
        texts: list[str] - English input sentences
        returns: dict with "last_hidden_state" key
        """
        inputs = self.tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=256
        )

        # Move to same device as model
        inputs = {k: v.to(next(self.model.parameters()).device) for k, v in inputs.items()}

        # ✅ returns BaseModelOutputWithPastAndCrossAttentions
        outputs = self.model(**inputs, return_dict=True)
        return outputs
