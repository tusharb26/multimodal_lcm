import os
import torch
from PIL import Image
from transformers import MT5Tokenizer

from src.model.multimodal_lcm import MultimodalLCM
from src.train.utils import load_checkpoint


def load_model(checkpoint_path, device="cuda"):
    """
    Loads a trained Multimodal LCM model with weights from checkpoint.
    """
    print(f"🔄 Loading model from checkpoint: {checkpoint_path}")
    model = MultimodalLCM(text_model_name="google/mt5-small").to(device)

    if os.path.exists(checkpoint_path):
        load_checkpoint(checkpoint_path, model, device=device)
        model.eval()
        print("✅ Model loaded and ready for inference.")
    else:
        raise FileNotFoundError(f"❌ Checkpoint not found at: {checkpoint_path}")

    return model


def infer(model, text, image_path, device="cuda"):
    """
    Perform English → Hindi translation with an image.
    Args:
        model: trained MultimodalLCM model
        text (str): English sentence
        image_path (str): path to corresponding image
    Returns:
        str: Generated Hindi translation
    """
    model.eval()
    image = Image.open(image_path).convert("RGB")
    input_texts = [text]
    input_images = [image]

    with torch.no_grad():
        translations = model.translate(input_texts, input_images)
    return translations[0]


if __name__ == "__main__":
    # --- Configuration ---
    checkpoint_path = "outputs/checkpoints/best_multimodal_lcm_epoch10.pt"  # Update as needed
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Load model
    model = load_model(checkpoint_path, device)

    # --- Example Inference ---
    english_text = "A man is playing football on the field."
    image_path = "data/test/images/img_001.jpg"  # Example test image

    print(f"\n📝 English: {english_text}")
    hindi_translation = infer(model, english_text, image_path, device)
    print(f"🔤 Hindi Translation: {hindi_translation}")
