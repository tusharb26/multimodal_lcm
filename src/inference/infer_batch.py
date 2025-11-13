import os
import torch
import pandas as pd
from PIL import Image
from tqdm import tqdm

from src.model.multimodal_lcm import MultimodalLCM
from src.train.utils import load_checkpoint, compute_bleu


def load_model(checkpoint_path, device="cuda"):
    """
    Load trained Multimodal LCM model with checkpoint weights.
    """
    print(f"🔄 Loading model from checkpoint: {checkpoint_path}")
    model = MultimodalLCM(text_model_name="google/mt5-small").to(device)

    if os.path.exists(checkpoint_path):
        load_checkpoint(checkpoint_path, model, device=device)
        model.eval()
        print("✅ Model loaded and ready for batch inference.")
    else:
        raise FileNotFoundError(f"❌ Checkpoint not found at {checkpoint_path}")

    return model


def infer_batch(model, csv_path, image_root, device="cuda"):
    """
    Run batch inference and compute BLEU score.
    CSV columns: image_path, src_eng, tgt_hin
    """
    df = pd.read_csv(csv_path)
    required_cols = ["image_path", "src_eng", "tgt_hin"]
    assert all(col in df.columns for col in required_cols), f"CSV must have columns: {required_cols}"

    predictions, references = [], []

    print(f"🚀 Starting batch inference on {len(df)} samples...")

    for _, row in tqdm(df.iterrows(), total=len(df)):
        eng_text = row["src_eng"]
        hin_ref = row["tgt_hin"]
        img_path = os.path.join(image_root, row["image_path"])

        try:
            image = Image.open(img_path).convert("RGB")
        except Exception as e:
            print(f"⚠️ Could not load image: {img_path} | Skipping...")
            continue

        with torch.no_grad():
            pred = model.translate([eng_text], [image])
        predictions.append(pred[0])
        references.append(hin_ref)

    # Compute BLEU score
    bleu_score = compute_bleu(references, predictions)

    # Save results
    output_df = pd.DataFrame({
        "image_path": df["image_path"],
        "src_eng": df["src_eng"],
        "tgt_hin": df["tgt_hin"],
        "predicted_hin": predictions
    })
    os.makedirs("outputs/results", exist_ok=True)
    output_csv = "outputs/results/batch_inference_results.csv"
    output_df.to_csv(output_csv, index=False, encoding="utf-8-sig")

    print(f"\n📊 BLEU Score: {bleu_score:.2f}")
    print(f"📁 Predictions saved to: {output_csv}")
    return bleu_score


if __name__ == "__main__":
    # --- Configuration ---
    checkpoint_path = "outputs/checkpoints/best_multimodal_lcm_epoch10.pt"
    test_csv = "data/test/test_data.csv"
    image_root = "data/test/images"
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Load trained model
    model = load_model(checkpoint_path, device)

    # Run batch inference + BLEU evaluation
    infer_batch(model, test_csv, image_root, device)
