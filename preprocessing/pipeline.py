# preprocessing/pipeline.py

import cv2
import numpy as np
import albumentations as A

IMG_SIZE = 224

# ── Preprocessing functions ──

def apply_clahe(img_bgr, clip_limit=2.0, tile_grid=(8, 8)):
    """
    Apply CLAHE to L channel in LAB colorspace.
    Enhances local contrast while preserving colors.
    """
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit,
 tileGridSize=tile_grid)
    l = clahe.apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]),
     cv2.COLOR_LAB2BGR)

def apply_gamma_correction(img_bgr, gamma=1.1):
    """
    Non-linear brightness correction.
    Lifts dark pixels more than bright pixels.
    gamma > 1 = brighten
    """
    inv_gamma = 1.0 / gamma
    table = np.array([
        ((i / 255.0) ** inv_gamma) * 255
        for i in range(256)
    ]).astype(np.uint8)
    return cv2.LUT(img_bgr, table)

def enhance_green_channel(img_bgr, boost=1.08):
    """
    Subtle 8% boost to green channel.
    Green channel carries strongest tissue
    contrast in otoscope imaging.
    """
    b, g, r = cv2.split(img_bgr.astype(np.float32))
    g = np.clip(g * boost, 0, 255)
    return cv2.merge([b, g, r]).astype(np.uint8)

def apply_unsharp_mask(img_bgr, strength=0.6,
                        blur_size=(5, 5)):
    """
    Sharpens membrane boundaries and diagnostic edges.
    Formula: Sharpened = Original + strength × EdgeMap
    """
    blurred   = cv2.GaussianBlur(img_bgr, blur_size, 0)
    sharpened = cv2.addWeighted(
        img_bgr, 1 + strength,
        blurred, -strength, 0
    )
    return np.clip(sharpened, 0, 255).astype(np.uint8)

def full_preprocess(img_bgr):
    """
    Complete preprocessing pipeline for otoscope images.
    Order matters:
      1. Gamma  → fix exposure first
      2. CLAHE  → enhance contrast on corrected image
      3. Green  → boost tissue detail
      4. Sharpen→ final edge enhancement
    """
    img = apply_gamma_correction(img_bgr, gamma=1.1)
    img = apply_clahe(img, clip_limit=2.0)
    img = enhance_green_channel(img, boost=1.08)
    img = apply_unsharp_mask(img, strength=0.6)
    return img


# ── Augmentation pipeline ──

augmentation_pipeline = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.3),
    A.RandomRotate90(p=0.5),
    A.Rotate(limit=25, p=0.5),
    A.Affine(
        translate_percent={
            "x": (-0.04, 0.04),
            "y": (-0.04, 0.04)
        },
        scale=(0.93, 1.07),
        rotate=(-12, 12),
        p=0.4
    ),
    A.RandomBrightnessContrast(
        brightness_limit=0.12,
        contrast_limit=0.12,
        p=0.5
    ),
    A.GaussianBlur(blur_limit=(3, 3), p=0.1),
    A.ElasticTransform(alpha=1, sigma=8, p=0.1),
    A.CoarseDropout(
        num_holes_range=(1, 2),
        hole_height_range=(8, 12),
        hole_width_range=(8, 12),
        p=0.2
    ),
    A.Resize(IMG_SIZE, IMG_SIZE),
])

resize_only = A.Compose([A.Resize(IMG_SIZE, IMG_SIZE)])


# ── Dataset builder ──

import os
from pathlib import Path
from tqdm import tqdm

SUPPORTED_EXTS = {'.jpg', '.jpeg', '.png',
                  '.bmp', '.tiff', '.webp'}

def build_processed_dataset(
    input_dir,
    output_dir,
    aug_per_image=4,
    apply_aug_to=('train',)
):
    """
    Builds preprocessed dataset from raw images.
    Saves base + augmented copies for train split.
    Val and test get only preprocessing + resize.
    """
    splits = ['train', 'valid', 'test']

    for split in splits:
        input_split  = Path(input_dir)  / split
        output_split = Path(output_dir) / split

        if not input_split.exists():
            print(f"⚠️  '{split}' not found, skipping.")
            continue

        class_dirs = [
            d for d in input_split.iterdir()
            if d.is_dir()
        ]
        print(f"\n📂 [{split}] — {len(class_dirs)} classes")

        total_in, total_out = 0, 0

        for class_dir in tqdm(class_dirs,
                               desc=f"  {split}"):
            out_dir = output_split / class_dir.name
            out_dir.mkdir(parents=True, exist_ok=True)

            images = [
                f for f in class_dir.iterdir()
                if f.suffix.lower() in SUPPORTED_EXTS
            ]

            for img_path in images:
                img = cv2.imread(str(img_path))
                if img is None:
                    continue

                total_in += 1
                processed = full_preprocess(img)
                img_rgb   = cv2.cvtColor(
                    processed, cv2.COLOR_BGR2RGB
                )

                if split not in apply_aug_to:
                    out = resize_only(image=img_rgb)['image']
                    out_bgr = cv2.cvtColor(
                        out, cv2.COLOR_RGB2BGR
                    )
                    cv2.imwrite(
                        str(out_dir / img_path.name),
                        out_bgr
                    )
                    total_out += 1
                else:
                    # Base image
                    base = resize_only(image=img_rgb)['image']
                    base_bgr = cv2.cvtColor(
                        base, cv2.COLOR_RGB2BGR
                    )
                    cv2.imwrite(
                        str(out_dir /
                            f"{img_path.stem}_base"
                            f"{img_path.suffix}"),
                        base_bgr
                    )
                    total_out += 1

                    # Augmented copies
                    for i in range(aug_per_image):
                        aug = augmentation_pipeline(
                            image=img_rgb
                        )['image']
                        aug_bgr = cv2.cvtColor(
                            aug, cv2.COLOR_RGB2BGR
                        )
                        cv2.imwrite(
                            str(out_dir /
                                f"{img_path.stem}_aug{i}"
                                f"{img_path.suffix}"),
                            aug_bgr
                        )
                        total_out += 1

        print(f"  ✅ {total_in} → {total_out} images saved")


if __name__ == "__main__":
    build_processed_dataset(
        input_dir  = "data/new_data",
        output_dir = "data/new_data_processed",
        aug_per_image = 4
    )