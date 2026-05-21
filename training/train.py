# training/train.py

from ultralytics import YOLO
import os

def train_model(
    dataset_path,
    results_dir   = "results",
    model_name    = "ear_yolov11n",
    epochs        = 50,
    img_size      = 224,
    batch_size    = 64,
    patience      = 10,
    lr            = 0.001,
    dropout       = 0.2,
):
    """
    Train YOLOv11n-cls on preprocessed ear disease dataset.

    Args:
        dataset_path: path to folder with train/val/test
        results_dir:  where to save weights and plots
        model_name:   subfolder name for this run
        epochs:       max training epochs
        img_size:     input image size (224 for YOLOv11n)
        batch_size:   images per batch (64 for T4 GPU)
        patience:     early stopping patience
        lr:           initial learning rate
        dropout:      classification head dropout
    """
    os.makedirs(results_dir, exist_ok=True)

    model = YOLO('yolo11n-cls.pt')

    results = model.train(
        data          = dataset_path,
        epochs        = epochs,
        imgsz         = img_size,
        batch         = batch_size,
        patience      = patience,
        optimizer     = 'AdamW',
        lr0           = lr,
        warmup_epochs = 3,
        dropout       = dropout,

        # Speed optimizations
        workers       = 4,
        cache         = True,
        amp           = True,
        rect          = False,

        # Disable built-in augmentation
        # (already applied in preprocessing)
        hsv_h=0.0, hsv_s=0.0, hsv_v=0.0,
        fliplr=0.0, flipud=0.0,
        degrees=0.0, translate=0.0,
        scale=0.0,  erasing=0.0,

        save          = True,
        plots         = True,
        project       = results_dir,
        name          = model_name,
        exist_ok      = True,
        verbose       = True,
    )

    best_path = f"{results_dir}/{model_name}/weights/best.pt"
    print(f"\n✅ Training complete!")
    print(f"📁 Best model: {best_path}")
    return best_path


if __name__ == "__main__":
    train_model(
        dataset_path = "data/new_data_processed",
        results_dir  = "results",
        model_name   = "ear_yolov11n",
    )