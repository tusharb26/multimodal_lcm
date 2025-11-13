import os
import torch
import sacrebleu


def save_checkpoint(model, optimizer, scheduler, epoch, path):
    """
    Save model, optimizer, scheduler, and epoch in a single checkpoint.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    checkpoint = {
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
        "epoch": epoch,
    }
    torch.save(checkpoint, path)
    print(f"💾 Checkpoint saved at {path}")


def load_checkpoint(path, model, optimizer=None, scheduler=None, device="cuda"):
    """
    Load model, optimizer, and scheduler states from checkpoint.
    Returns last epoch number if available.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"❌ Checkpoint not found: {path}")

    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint["model_state"])

    if optimizer and "optimizer_state" in checkpoint and checkpoint["optimizer_state"] is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state"])

    if scheduler and "scheduler_state" in checkpoint and checkpoint["scheduler_state"] is not None:
        scheduler.load_state_dict(checkpoint["scheduler_state"])

    epoch = checkpoint.get("epoch", 0)
    print(f"✅ Loaded checkpoint from {path} (epoch {epoch})")
    return epoch


def compute_bleu(references, hypotheses):
    """
    Compute BLEU score using sacrebleu.
    Args:
        references (List[str]): Ground truth Hindi translations.
        hypotheses (List[str]): Model-generated Hindi translations.
    Returns:
        float: BLEU score.
    """
    if len(references) != len(hypotheses):
        raise ValueError("Reference and hypothesis lengths do not match!")

    bleu = sacrebleu.corpus_bleu(hypotheses, [references])
    print(f"📊 BLEU Score: {bleu.score:.2f}")
    return bleu.score


def freeze_module(module):
    """
    Utility to freeze a module’s parameters (e.g., CLIP encoder).
    """
    for param in module.parameters():
        param.requires_grad = False


def unfreeze_module(module):
    """
    Utility to unfreeze a module’s parameters (e.g., fine-tuning mT5).
    """
    for param in module.parameters():
        param.requires_grad = True


def count_trainable_parameters(model):
    """
    Count total and trainable parameters.
    """
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total:,} | Trainable: {trainable:,}")
    return total, trainable
