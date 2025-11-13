import os
import shutil
import pandas as pd
from sklearn.model_selection import train_test_split
from tqdm import tqdm


def split_dataset(csv_path="data/dataset.csv", image_root="data/images", output_dir="data",
                  test_size=0.15, val_size=0.15, seed=42):
    """
    Splits dataset.csv (with columns: image_name, english_caption, hindi_caption)
    into train/val/test splits and copies corresponding images.
    """
    # Load dataset
    df = pd.read_csv(csv_path)

    # Auto-rename your dataset columns to match pipeline expectations
    rename_map = {
        "image_name": "image_path",
        "english_caption": "src_eng",
        "hindi_caption": "tgt_hin"
    }
    df = df.rename(columns=rename_map)

    required_cols = ["image_path", "src_eng", "tgt_hin"]
    assert all(col in df.columns for col in required_cols), f"CSV must contain columns: {required_cols}"

    # Split into train/val/test
    train_df, temp_df = train_test_split(df, test_size=(test_size + val_size), random_state=seed, shuffle=True)
    val_rel = val_size / (test_size + val_size)
    val_df, test_df = train_test_split(temp_df, test_size=(1 - val_rel), random_state=seed)

    # Define split folders
    splits = {
        "train": train_df,
        "val": val_df,
        "test": test_df
    }

    # Create directories and copy images
    for split_name, split_df in splits.items():
        split_dir = os.path.join(output_dir, split_name)
        img_dir = os.path.join(split_dir, "images")
        os.makedirs(img_dir, exist_ok=True)

        print(f"\n📂 Creating {split_name} split with {len(split_df)} samples...")
        for _, row in tqdm(split_df.iterrows(), total=len(split_df), desc=f"Copying {split_name} images"):
            src_img = os.path.join(image_root, row["image_path"])
            dest_img = os.path.join(img_dir, os.path.basename(row["image_path"]))

            if os.path.exists(src_img):
                shutil.copy(src_img, dest_img)
            else:
                print(f"⚠️ Warning: Image not found -> {src_img}")

        # Save updated CSV for this split
        split_df["image_path"] = split_df["image_path"].apply(lambda x: os.path.basename(x))
        split_df.to_csv(os.path.join(split_dir, f"{split_name}_data.csv"), index=False, encoding="utf-8-sig")

    print("\n✅ Dataset split and image copying complete!")
    print(f"Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")
    print(f"Images copied to {output_dir}/<split>/images/")


if __name__ == "__main__":
    split_dataset(
        csv_path="data/dataset.csv",
        image_root="data/images",
        output_dir="data",
        test_size=0.15,
        val_size=0.15,
        seed=42
    )
