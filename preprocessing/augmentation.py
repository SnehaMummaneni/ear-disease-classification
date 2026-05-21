# preprocessing/augmentation.py
# Dedicated augmentation pipeline for ear disease images
#
# Design decisions:
# - Conservative geometric augmentation (ear has no fixed orientation)
# - Mild brightness/contrast (preserving diagnostic colors is critical)
# - No heavy noise (medical images must remain clinically interpretable)
# - No aggressive color augmentation (color IS the diagnostic feature)
#   Lesson learned from V2 experiment: heavy color aug (±30% brightness,
#   hue/sat shifts) caused model to ignore color → failed on external images

import albumentations as A

IMG_SIZE = 224

# ── Training augmentation ──
# Applied ONLY to train split
# Each image gets AUG_PER_IMAGE different random versions

augmentation_pipeline = A.Compose([

    # ── Geometric transforms ──
    # Ear canal has no fixed orientation in otoscope images
    # Doctor can hold scope at any angle → safe to flip/rotate

    A.HorizontalFlip(p=0.5),
    # p=0.5 → 50% chance of mirror left↔right

    A.VerticalFlip(p=0.3),
    # p=0.3 → 30% chance of mirror top↔bottom

    A.RandomRotate90(p=0.5),
    # Rotates by exactly 0°, 90°, 180° or 270° randomly
    # p=0.5 → applied to half of images

    A.Rotate(limit=25, p=0.5),
    # Fine rotation: random angle between -25° and +25°
    # Simulates slight tilt of otoscope during capture

    A.Affine(
        translate_percent={
            "x": (-0.04, 0.04),
            "y": (-0.04, 0.04)
        },
        # Shifts image up to 4% left/right/up/down
        # Simulates off-center otoscope positioning

        scale=(0.93, 1.07),
        # Zooms between 93% and 107%
        # Simulates different working distances

        rotate=(-12, 12),
        # Additional fine rotation up to ±12°

        p=0.4
        # Applied to 40% of images
    ),

    # ── Color transforms ──
    # Conservative — color is diagnostically critical
    # Redness=inflammation, Yellow=wax, White=scarring
    # DO NOT use HueSaturationValue here — destroys color meaning

    A.RandomBrightnessContrast(
        brightness_limit=0.12,
        # ±12% brightness — simulates different otoscope light intensity
        # Kept conservative — V2 experiment proved ±30% destroys accuracy

        contrast_limit=0.12,
        # ±12% contrast variation

        p=0.5
        # Applied to 50% of images
    ),

    # ── Blur ──
    # Very rarely applied — medical images need sharpness
    A.GaussianBlur(
        blur_limit=(3, 3),
        # Smallest possible blur (3×3 kernel)
        p=0.1
        # Only 10% of images — simulates slight focus issues
    ),

    # ── Structural ──
    A.ElasticTransform(
        alpha=1,
        # Very low intensity distortion
        sigma=8,
        # High smoothness — gentle rubber-sheet warping
        p=0.1
        # 10% of images — simulates membrane shape variation
    ),

    # ── Dropout ──
    # Forces model to look at whole image, not rely on one region
    A.CoarseDropout(
        num_holes_range=(1, 2),
        # Drops 1 or 2 rectangular patches
        hole_height_range=(8, 12),
        hole_width_range=(8, 12),
        # Each patch: 8-12 pixels tall and wide
        p=0.2
        # 20% of images
    ),

    # ── Always applied last ──
    A.Resize(IMG_SIZE, IMG_SIZE),
    # Standardize all images to 224×224 for model input
])


# ── Validation/Test transform ──
# NO augmentation for val and test
# Only resize to standard input size
# Val and test must reflect real-world conditions

resize_only = A.Compose([
    A.Resize(IMG_SIZE, IMG_SIZE),
])


# ── What we deliberately excluded and why ──
#
# A.HueSaturationValue → EXCLUDED
#   Color (hue/saturation) IS the diagnostic feature
#   Redness = inflammation, Yellow = cerumen, White = myringosclerosis
#   V2 experiment: adding hue/sat shifts caused model to ignore color
#   → misclassified cerumen as acute otitis on external image
#
# A.GaussNoise → EXCLUDED
#   Noise can mimic pathological texture features
#   Model might learn noise as disease indicator
#
# A.ImageCompression → EXCLUDED from final pipeline
#   Tried in V2 — combined with other color aug it hurt generalization
#
# A.CLAHE in augmentation → EXCLUDED
#   CLAHE already applied in preprocessing pipeline
#   Applying twice over-enhances contrast unnaturally