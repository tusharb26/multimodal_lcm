# src/model/multimodal_lcm.py
import torch
import torch.nn as nn
from transformers import MT5Tokenizer, MT5ForConditionalGeneration

from src.encoders.text_encoder_mt5 import MT5TextEncoder
from src.encoders.image_encoder_clip import ImageEncoderCLIP
from src.fusion.cross_attention_fusion import CrossAttentionFusion


class MultimodalLCM(nn.Module):
    """
    Multimodal Large Concept Model (LCM) for English → Hindi translation.

    Components:
      - mT5 Encoder (English text)
      - CLIP Image Encoder
      - Cross-Attention Fusion (Text ↔ Image)
      - mT5 Decoder (Hindi generation)
    """

    def __init__(
        self,
        text_model_name="google/mt5-base",
        fusion_dim=768,
        image_embed_dim=512,
        num_fusion_heads=8,
        num_fusion_layers=2,
        device="cuda" if torch.cuda.is_available() else "cpu"
    ):
        super().__init__()
        self.device = device

        # 1️⃣ Shared Tokenizer (used for both encoding and decoding)
        self.tokenizer = MT5Tokenizer.from_pretrained(text_model_name)

        # 2️⃣ Text Encoder (mT5 encoder)
        self.text_encoder = MT5TextEncoder(model_name=text_model_name)

        # 3️⃣ Image Encoder (CLIP)
        self.image_encoder = ImageEncoderCLIP()

        # 4️⃣ Cross-Attention Fusion (fuse image and text representations)
        self.fusion_module = CrossAttentionFusion(
            text_dim=fusion_dim,
            img_dim=image_embed_dim,
            d_model=fusion_dim,
            num_heads=num_fusion_heads,
            dropout=0.1
        )

        # 5️⃣ mT5 Model (we’ll reuse its decoder for generation)
        self.mt5_model = MT5ForConditionalGeneration.from_pretrained(text_model_name)

    def forward(self, input_texts, input_images, target_texts=None):
        """
        input_texts: list[str] - English sentences
        input_images: list[PIL.Image] or tensors
        target_texts: list[str] - Hindi sentences (optional)
        """

        # Step 1: Encode text → (B, T, D)
        text_outputs = self.text_encoder(input_texts)
        text_embeds = text_outputs["last_hidden_state"]

        # Step 2: Encode images → (B, D_img)
        image_embeds = self.image_encoder(input_images)

        # Step 3: Fuse text + image
        fused_embeds, _ = self.fusion_module(text_embeds, image_embeds)

        # Step 4: Decoder forward
        if target_texts is not None:
            labels = self.tokenizer(
                target_texts,
                return_tensors="pt",
                padding=True,
                truncation=True
            ).input_ids.to(self.device)

            outputs = self.mt5_model(
                inputs_embeds=fused_embeds,
                labels=labels
            )
            return outputs  # contains loss, logits, etc.

        else:
            # Inference / Generation mode
            generated_ids = self.mt5_model.generate(
                inputs_embeds=fused_embeds,
                max_length=64,
                num_beams=4
            )
            return generated_ids

    @torch.no_grad()
    def translate(self, input_texts, input_images, max_len=64):
        """
        Perform English+Image → Hindi translation (inference mode)
        """
        self.eval()
        text_outputs = self.text_encoder(input_texts)
        text_embeds = text_outputs["last_hidden_state"]
        image_embeds = self.image_encoder(input_images)
        fused_embeds, _ = self.fusion_module(text_embeds, image_embeds)

        generated_ids = self.mt5_model.generate(
            inputs_embeds=fused_embeds,
            max_length=max_len,
            num_beams=4
        )
        translations = self.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
        return translations
