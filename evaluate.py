import os
import torch
from datetime import datetime
from src.inference.infer_batch import infer_batch, load_model


def evaluate_model(
    checkpoint_path="outputs/checkpoints/best_multimodal_lcm_epoch10.pt",
    test_csv="data/test/test_data.csv",
    image_root="data/test/images",
    device="cuda" if torch.cuda.is_available() else "cpu"
):
    """
    Evaluate trained Multimodal LCM on the test dataset.
    Computes BLEU (and optionally CHRF++) and logs results.
    """
    print("============================================")
    print("📊 EVALUATION: Multimodal English→Hindi Translation")
    print("============================================")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Test CSV:   {test_csv}")
    print(f"Device:     {device}")
    print("--------------------------------------------")

    # Load trained model
    model = load_model(checkpoint_path, device)

    # Run inference & BLEU evaluation
    bleu_score = infer_batch(model, test_csv, image_root, device)

    # Save evaluation log
    os.makedirs("outputs/results", exist_ok=True)
    log_file = "outputs/results/evaluation_log.txt"
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(f"\n=== Evaluation {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} ===\n")
        f.write(f"Checkpoint: {checkpoint_path}\n")
        f.write(f"Test Set: {test_csv}\n")
        f.write(f"BLEU Score: {bleu_score:.2f}\n")
        f.write("--------------------------------------------\n")

    print(f"\n✅ Evaluation complete. BLEU Score: {bleu_score:.2f}")
    print(f"🧾 Results logged in: {log_file}")


if __name__ == "__main__":
    evaluate_model(
        checkpoint_path="outputs/checkpoints/best_multimodal_lcm_epoch10.pt",
        test_csv="data/test/test_data.csv",
        image_root="data/test/images"
    )
