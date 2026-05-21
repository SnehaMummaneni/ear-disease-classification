# evaluation/predict_single.py

import cv2
import numpy as np
import matplotlib.pyplot as plt
from ultralytics import YOLO
import sys
sys.path.append('..')
from preprocessing.pipeline import full_preprocess

def predict(image_path, model_path, threshold=80.0):
    """
    Predict ear disease from a single image.
    Applies full preprocessing pipeline before prediction.
    Shows confidence bar chart.

    Args:
        image_path: path to input image
        model_path: path to trained .pt model
        threshold:  confidence below this → refer to specialist
    """
    model   = YOLO(model_path)
    img_raw = cv2.imread(image_path)

    if img_raw is None:
        print(f"❌ Cannot load: {image_path}")
        return

    # Preprocess
    img_proc = full_preprocess(img_raw)
    tmp      = '/tmp/single_pred.jpg'
    cv2.imwrite(tmp, img_proc)

    # Predict
    result     = model.predict(tmp, verbose=False)[0]
    pred_label = result.names[result.probs.top1]
    confidence = float(result.probs.top1conf) * 100

    all_probs = sorted(
        [(result.names[j],
          float(result.probs.data[j]) * 100)
         for j in range(len(result.names))],
        key=lambda x: x[1], reverse=True
    )

    # Visualize
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    axes[0].imshow(cv2.cvtColor(img_raw,
                                cv2.COLOR_BGR2RGB))
    axes[0].set_title("Original", fontweight='bold')
    axes[0].axis('off')

    axes[1].imshow(cv2.cvtColor(img_proc,
                                cv2.COLOR_BGR2RGB))
    axes[1].set_title("Preprocessed\n(CLAHE+Gamma+Sharpen)",
                      fontweight='bold')
    axes[1].axis('off')

    labels  = [p[0] for p in all_probs]
    values  = [p[1] for p in all_probs]
    colors  = ['#2ECC71' if l == pred_label
               else '#3498DB' for l in labels]
    bars    = axes[2].barh(labels, values, color=colors)
    axes[2].set_xlim(0, 110)
    axes[2].set_xlabel('Confidence (%)')
    axes[2].axvline(x=50, color='red',
                    linestyle='--', alpha=0.4)

    title_color = 'green' if confidence >= threshold \
                  else 'red'
    axes[2].set_title(
        f"Prediction: {pred_label}\n"
        f"Confidence: {confidence:.1f}%",
        fontweight='bold', color=title_color
    )
    for bar, val in zip(bars, values):
        if val > 1:
            axes[2].text(
                val+1,
                bar.get_y() + bar.get_height()/2,
                f'{val:.1f}%', va='center', fontsize=8
            )

    plt.suptitle('YOLOv11n-cls — Ear Disease Classification',
                 fontweight='bold')
    plt.tight_layout()
    plt.savefig('results/single_prediction.png',
                dpi=150, bbox_inches='tight')
    plt.show()

    # Print result
    print("\n" + "="*45)
    print("🔬 DIAGNOSIS PREDICTION")
    print("="*45)
    if confidence < threshold:
        print(f"⚠️  LOW CONFIDENCE — REFER TO SPECIALIST")
    print(f"Predicted : {pred_label}")
    print(f"Confidence: {confidence:.2f}%")
    print("\nAll probabilities:")
    for label, prob in all_probs:
        bar = '█' * int(prob / 5)
        print(f"  {label:25s} {prob:5.1f}% {bar}")
    print("="*45)

    return pred_label, confidence


if __name__ == "__main__":
    predict(
        image_path = "data/sample_images/test_ear.jpg",
        model_path = "models/best_model.pt"
    )