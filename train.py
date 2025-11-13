import sys
import os
import yaml
import torch

# Add parent directory (project root) to Python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/..")

# Import main training logic from src
from src.train.train import train_model, load_configs


if __name__ == "__main__":
    # -----------------------------------------------
    # ✅ Build absolute paths so config files are always found
    # -----------------------------------------------
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_config_path = os.path.join(base_dir, "config", "model_config.yaml")
    train_config_path = os.path.join(base_dir, "config", "training_config.yaml")

    # -----------------------------------------------
    # ✅ Load configuration files
    # -----------------------------------------------
    with open(model_config_path, "r") as f:
        model_config = yaml.safe_load(f)
    with open(train_config_path, "r") as f:
        train_config = yaml.safe_load(f)

    print("✅ Configurations loaded successfully")
    print(f"Model: {model_config['text_encoder']['model_name']}")
    print(f"Training CSV: {train_config['data']['train_csv']}")

    # -----------------------------------------------
    # ✅ Start training
    # -----------------------------------------------
    train_model(model_config, train_config)
