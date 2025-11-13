# src/data/preprocess.py
from torchvision import transforms
from PIL import Image
import torch


def get_image_transform(size=224):
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
    ])


def collate_fn(batch, text_tokenizer, tgt_tokenizer, clip_processor, max_src_len=128, max_tgt_len=64, device="cuda"):
    """
    batch: list of dicts from MultimodalDataset
    tokenizers: text_tokenizer for encoder (MT5 tokenizer),
                tgt_tokenizer for labels (we reuse MT5 tokenizer for target)
    clip_processor: CLIPProcessor to convert images into pixel_values
    Returns dict of batched tensors on CPU (caller will .to(device))
    """
    src_texts = [b["src"] for b in batch]
    tgt_texts = [b["tgt"] for b in batch]
    images = [b["image"] for b in batch]

    # encode source texts (encoder tokenizer)
    enc = text_tokenizer(src_texts, padding=True, truncation=True, max_length=max_src_len, return_tensors="pt")
    # encode targets as labels (use as_target_tokenizer if using seq2seq models)
    with tgt_tokenizer.as_target_tokenizer():
        lbl = tgt_tokenizer(tgt_texts, padding=True, truncation=True, max_length=max_tgt_len, return_tensors="pt")

    # image preprocessing via CLIP processor
    clip_inputs = clip_processor(images=images, return_tensors="pt")
    # clip_inputs['pixel_values'] shape: (B, C, H, W)

    batch_dict = {
        "input_ids": enc["input_ids"],                 # (B, T_src)
        "attention_mask": enc["attention_mask"],       # (B, T_src)
        "labels": lbl["input_ids"],                    # (B, T_tgt)
        "images": clip_inputs["pixel_values"],         # (B, C, H, W)
    }
    return batch_dict
