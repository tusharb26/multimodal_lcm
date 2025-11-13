# D:\multimodal_lcm\src\train\train.py
import os
import yaml
import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup

from src.model.multimodal_lcm import MultimodalLCM
from src.data.dataset_loader import MultimodalDataset
from src.train.utils import save_checkpoint, compute_bleu, count_trainable_parameters


# ================================================================
# CONFIG LOADER
# ================================================================
def load_configs(model_cfg_path="config/model_config.yaml", train_cfg_path="config/training_config.yaml"):
    """Load YAML configuration files safely."""
    with open(model_cfg_path, "r") as f:
        model_config = yaml.safe_load(f)
    with open(train_cfg_path, "r") as f:
        train_config = yaml.safe_load(f)
    return model_config, train_config


# ================================================================
# TRAINING + VALIDATION LOOPS
# ================================================================
def train_epoch(model, dataloader, optimizer, scheduler, device, accumulation_steps=1):
    model.train()
    total_loss = 0.0
    optimizer.zero_grad()

    for step, batch in enumerate(dataloader):
        input_texts = batch["src"]
        input_images = batch["image"].to(device)
        target_texts = batch["tgt"]

        outputs = model(
            input_texts=input_texts,
            input_images=input_images,
            target_texts=target_texts
        )

        loss = outputs.loss / accumulation_steps
        loss.backward()

        if (step + 1) % accumulation_steps == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

        total_loss += loss.item() * accumulation_steps

    return total_loss / len(dataloader)


def validate_epoch(model, dataloader, device):
    model.eval()
    total_loss = 0.0
    references, predictions = [], []

    with torch.no_grad():
        for batch in dataloader:
            input_texts = batch["src"]
            input_images = batch["image"].to(device)
            target_texts = batch["tgt"]

            outputs = model(
                input_texts=input_texts,
                input_images=input_images,
                target_texts=target_texts
            )
            total_loss += outputs.loss.item()

            preds = model.translate(input_texts, input_images)
            predictions.extend(preds)
            references.extend(target_texts)

    avg_loss = total_loss / len(dataloader)
    bleu = compute_bleu(references, predictions)
    return avg_loss, bleu


# ================================================================
# TRAINING FUNCTION
# ================================================================
def train_model(model_config, train_config):
    """Main training function."""
    device = train_config["device"] if torch.cuda.is_available() else "cpu"
    print(f"🚀 Using device: {device}")

    # -------------------------------
    # Data loading
    # -------------------------------
    data_cfg = train_config["data"]
    train_data = MultimodalDataset(data_cfg["train_csv"], data_cfg["image_root"])
    val_data = MultimodalDataset(data_cfg["val_csv"], data_cfg["image_root"])

    train_loader = DataLoader(train_data, batch_size=data_cfg["batch_size"], shuffle=True)
    val_loader = DataLoader(val_data, batch_size=data_cfg["batch_size"])

    # -------------------------------
    # Model setup
    # -------------------------------
    model = MultimodalLCM(
        text_model_name=model_config["text_encoder"]["model_name"],
        fusion_dim=model_config["fusion"]["fusion_dim"],
        image_embed_dim=model_config["image_encoder"]["image_embed_dim"]
    ).to(device)

    count_trainable_parameters(model)

    # -------------------------------
    # Optimizer + Scheduler
    # -------------------------------
    training_cfg = train_config["training"]

    # Ensure all numeric values are floats
    for key in ["lr", "weight_decay", "warmup_ratio"]:
        if isinstance(training_cfg[key], str):
            training_cfg[key] = float(training_cfg[key])

    optimizer = AdamW(
        model.parameters(),
        lr=training_cfg["lr"],
        weight_decay=training_cfg["weight_decay"]
    )

    total_steps = len(train_loader) * training_cfg["num_epochs"]
    warmup_steps = int(total_steps * training_cfg["warmup_ratio"])

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps
    )

    # -------------------------------
    # Checkpointing
    # -------------------------------
    ckpt_cfg = train_config["checkpoints"]
    output_dir = ckpt_cfg["output_dir"]
    os.makedirs(output_dir, exist_ok=True)

    best_val_loss = float("inf")
    best_bleu = 0.0

    # -------------------------------
    # Training loop
    # -------------------------------
    for epoch in range(training_cfg["num_epochs"]):
        print(f"\n===== Epoch {epoch + 1}/{training_cfg['num_epochs']} =====")
        train_loss = train_epoch(
            model, train_loader, optimizer, scheduler,
            device, training_cfg["gradient_accumulation_steps"]
        )
        val_loss, bleu = validate_epoch(model, val_loader, device)

        print(f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | BLEU: {bleu:.2f}")

        # Save checkpoint if improved
        if val_loss < best_val_loss or bleu > best_bleu:
            best_val_loss = val_loss
            best_bleu = bleu
            ckpt_path = os.path.join(output_dir, f"best_multimodal_lcm_epoch{epoch + 1}.pt")
            save_checkpoint(model, optimizer, scheduler, epoch, ckpt_path)

    print("✅ Training complete.")


# ================================================================
# ENTRY POINT
# ================================================================
if __name__ == "__main__":
    model_config, train_config = load_configs()
    train_model(model_config, train_config)
