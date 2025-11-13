import torch
import torch.nn as nn
from transformers import CLIPProcessor, CLIPModel


class ImageEncoderCLIP(nn.Module):
    """
    Image encoder using OpenAI's CLIP.
    Extracts semantic embeddings from images aligned with text embeddings.
    """

    def __init__(self, model_name="openai/clip-vit-base-patch32", freeze=True):
        super().__init__()
        print(f"🖼️ Loading CLIP image encoder: {model_name}")

        # Load pretrained CLIP model and processor
        self.clip_model = CLIPModel.from_pretrained(model_name)
        self.processor = CLIPProcessor.from_pretrained(model_name)

        # Optionally freeze weights to save GPU memory
        if freeze:
            for param in self.clip_model.parameters():
                param.requires_grad = False

        # CLIP image encoder outputs embeddings of dimension 512
        self.output_dim = self.clip_model.config.projection_dim

    def forward(self, images):
        """
        images: list of PIL.Image or tensor batch (B, 3, H, W)
        Returns:
            image_embeds: torch.FloatTensor of shape (B, 512)
        """
        device = next(self.clip_model.parameters()).device

        if isinstance(images, list):
            inputs = self.processor(images=images, return_tensors="pt", padding=True)
        else:
            # In case dataloader provides tensors directly
            inputs = {"pixel_values": images}

        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.clip_model.get_image_features(**inputs)

        # Normalize embeddings (L2 norm)
        image_embeds = outputs / outputs.norm(dim=-1, keepdim=True)
        return image_embeds
