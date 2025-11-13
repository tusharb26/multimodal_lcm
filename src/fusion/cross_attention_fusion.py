# src/fusion/cross_attention_fusion.py
import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossAttentionFusion(nn.Module):
    """
    Cross-attention fusion module for text (queries) and image (keys/values).
    - text_embeds: (B, T_text, D_text)
    - image_embeds: (B, D_img)  OR (B, N_img, D_img)
    Returns:
    - fused_text: (B, T_text, d_model)   # text sequence enriched by image context
    - image_slots: (B, num_image_slots, d_model)  # projected image slots (optional useful memory)
    """

    def __init__(
        self,
        text_dim: int,
        img_dim: int,
        d_model: int = 768,
        num_image_slots: int = 4,
        num_heads: int = 8,
        ffn_ratio: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = d_model
        self.num_image_slots = num_image_slots

        # Project text embeddings -> d_model (if already same dim, it's identity)
        self.text_proj = nn.Linear(text_dim, d_model) if text_dim != d_model else nn.Identity()

        # Project image embeddings -> (num_image_slots * d_model)
        # If image_embeds already a sequence (N_img, D_img), user can pass them and we handle that too.
        self.img_to_slots = nn.Linear(img_dim, num_image_slots * d_model)

        # Cross-attention: text queries attend to image slots (K,V)
        self.cross_attn = nn.MultiheadAttention(embed_dim=d_model, num_heads=num_heads, dropout=dropout, batch_first=True)

        # LayerNorm + residual
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        # FFN after cross-attention
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_ratio * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_ratio * d_model, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, text_embeds: torch.Tensor, image_embeds: torch.Tensor):
        """
        Args:
            text_embeds: Tensor, shape (B, T_text, D_text)
            image_embeds: Tensor, either:
                - (B, D_img)  single pooled image vector per example
                - (B, N_img, D_img) sequence of image features (e.g., patch tokens)
        Returns:
            fused_text: (B, T_text, d_model)
            image_slots: (B, num_image_slots, d_model)
        """

        B = text_embeds.size(0)

        # Project text
        q = self.text_proj(text_embeds)  # (B, T_text, d_model)

        # Convert image_embeds to slots
        if image_embeds.dim() == 2:
            # (B, D_img) -> project -> (B, num_image_slots * d_model) -> (B, num_image_slots, d_model)
            slots = self.img_to_slots(image_embeds).view(B, self.num_image_slots, self.d_model)
        elif image_embeds.dim() == 3:
            # image_embeds is (B, N_img, D_img)
            # first pool or project each token -> then optionally reduce/reshape to num_image_slots
            # simple strategy: mean pool across N_img, then use same projection
            pooled = image_embeds.mean(dim=1)  # (B, D_img)
            slots = self.img_to_slots(pooled).view(B, self.num_image_slots, self.d_model)
        else:
            raise ValueError("image_embeds must be shape (B, D_img) or (B, N_img, D_img)")

        # normalize slots for stability
        slots = F.normalize(slots, dim=-1)

        # Cross-attention: queries = q (text), keys/values = slots (image)
        # MultiheadAttention with batch_first=True expects (B, L, E)
        attn_out, attn_weights = self.cross_attn(query=q, key=slots, value=slots, need_weights=True)
        # Residual + Norm
        x = self.norm1(q + attn_out)

        # FFN
        ffn_out = self.ffn(x)
        fused = self.norm2(x + ffn_out)  # (B, T_text, d_model)

        return fused, slots


# Example usage:
if __name__ == "__main__":
    B = 2
    T = 10
    text_dim = 1024
    img_dim = 512
    text_emb = torch.randn(B, T, text_dim)
    img_emb = torch.randn(B, img_dim)  # pooled CLIP feature

    fusion = CrossAttentionFusion(text_dim=text_dim, img_dim=img_dim, d_model=768, num_image_slots=4)
    fused_text, img_slots = fusion(text_emb, img_emb)
    print("fused_text:", fused_text.shape)   # (B, T, 768)
    print("img_slots:", img_slots.shape)     # (B, 4, 768)
