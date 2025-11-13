import os
import pandas as pd
from torch.utils.data import Dataset
from PIL import Image
import torch
from torchvision import transforms


class MultimodalDataset(Dataset):
    """
    CSV columns: image_path, src_eng, tgt_hin
    Returns:
      - image: Tensor (C, H, W)
      - src: English text (string)
      - tgt: Hindi text (string)
    """

    def __init__(self, csv_path, image_root, image_size=224):
        self.df = pd.read_csv(csv_path)
        assert all(col in self.df.columns for col in ["image_path", "src_eng", "tgt_hin"]), \
            "CSV must contain columns: ['image_path', 'src_eng', 'tgt_hin']"
        self.image_root = image_root

        # ✅ Define image preprocessing transform (compatible with CLIP)
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.48145466, 0.4578275, 0.40821073],
                std=[0.26862954, 0.26130258, 0.27577711]
            ),
        ])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = os.path.join(self.image_root, row["image_path"])

        # ✅ Load and preprocess image
        image = Image.open(img_path).convert("RGB")
        image = self.transform(image)  # Convert PIL → Tensor

        src_text = str(row["src_eng"])
        tgt_text = str(row["tgt_hin"])

        return {
            "image": image,   # Tensor (3, 224, 224)
            "src": src_text,
            "tgt": tgt_text
        }
