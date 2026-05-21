# evaluation/evaluate.py

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from ultralytics import YOLO
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_curve, auc,
    precision_recall_curve,
    average_precision_score,
    accuracy_score, f1_score
)
from sklearn.preprocessing import label_binarize

# Import preprocessing pipeline
import sys
sys.path.append('..')
from preprocessing.pipeline import full_preprocess

SUPPORTED_EXTS = {'.jpg', '.jpeg', '.png', '.bmp'}

def run_evaluation(model_path, test_path, results_dir):
    """
    Complete evaluation pipeline:
    - Accuracy, Precision, Recall, F1
    - Confusion Matrix
    - ROC Curves + AUC
    - Precision-Recall Curves + AP
    - Visual prediction grid
    """
    os.makedirs(results_dir, exist_ok=True)

    model   = YOLO(model_path)
    test_p  = Path(test_path)
    classes = sorted([
        d.name for d in test_p.iterdir() if d.is_dir()
    ])
    class_to_idx = {c: i for i, c in enumerate(classes)}

    # ── Run predictions ──
    print("🔍 Running predictions on test set...")
    y_true, y_pred, y_scores = [], [], []

    for cls_name in classes:
        cls_path = test_p / cls_name
        images   = [
            f for f in cls_path.iterdir()
            if f.suffix.lower() in SUPPORTED_EXTS
        ]
        for img_path in images:
            img = cv2.imread(str(img_path))
            if img is None:
                continue

            processed = full_preprocess(img)
            tmp = '/tmp/eval_img.jpg'
            cv2.imwrite(tmp, processed)

            result     = model.predict(tmp, verbose=False)[0]
            pred_name  = result.names[result.probs.top1]
            probs      = [
                float(result.probs.data[i])
                for i in range(len(classes))
            ]

            y_true.append(class_to_idx[cls_name])
            y_pred.append(class_to_idx.get(pred_name, -1))
            y_scores.append(probs)

    y_true   = np.array(y_true)
    y_pred   = np.array(y_pred)
    y_scores = np.array(y_scores)

    print(f"✅ {len(y_true)} test images evaluated\n")

    # ── Classification report ──
    print("=" * 60)
    print("CLASSIFICATION REPORT")
    print("=" * 60)
    report = classification_report(
        y_true, y_pred,
        target_names=classes, digits=4
    )
    print(report)
    with open(
        f'{results_dir}/classification_report.txt', 'w'
    ) as f:
        f.write(report)

    # ── Summary metrics ──
    acc  = accuracy_score(y_true, y_pred)
    f1   = f1_score(y_true, y_pred, average='weighted')
    print(f"Accuracy : {acc*100:.2f}%")
    print(f"F1 Score : {f1*100:.2f}%")

    # ── Confusion matrix ──
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues',
        xticklabels=classes, yticklabels=classes,
        linewidths=0.5, ax=ax
    )
    ax.set_xlabel('Predicted', fontweight='bold')
    ax.set_ylabel('Actual',    fontweight='bold')
    ax.set_title(
        'Confusion Matrix — YOLOv11n-cls\n'
        'Ear Disease Classification',
        fontweight='bold'
    )
    plt.xticks(rotation=30, ha='right')
    plt.tight_layout()
    plt.savefig(
        f'{results_dir}/confusion_matrix.png',
        dpi=150, bbox_inches='tight'
    )
    plt.close()
    print("✅ Confusion matrix saved")

    # ── ROC Curves ──
    y_true_bin = label_binarize(
        y_true, classes=list(range(len(classes)))
    )
    colors = ['#E74C3C','#3498DB','#2ECC71',
               '#9B59B6','#F39C12']
    roc_data = {}

    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()

    for i, cls_name in enumerate(classes):
        fpr, tpr, _ = roc_curve(
            y_true_bin[:, i], y_scores[:, i]
        )
        roc_auc = auc(fpr, tpr)
        roc_data[cls_name] = roc_auc

        axes[i].plot(fpr, tpr, color='#2ECC71',
                     lw=2, label=f'AUC={roc_auc:.4f}')
        axes[i].plot([0,1],[0,1],'k--',lw=1,alpha=0.5)
        axes[i].fill_between(fpr, tpr,
                              alpha=0.1, color='#2ECC71')
        axes[i].set_title(
            f'{cls_name}\nAUC={roc_auc:.4f}',
            fontweight='bold'
        )
        axes[i].set_xlabel('FPR')
        axes[i].set_ylabel('TPR')
        axes[i].legend(loc='lower right')
        axes[i].grid(alpha=0.3)

    # All classes combined
    for i, (cls, col) in enumerate(
            zip(classes, colors)):
        fpr, tpr, _ = roc_curve(
            y_true_bin[:, i], y_scores[:, i]
        )
        axes[5].plot(
            fpr, tpr, color=col, lw=2,
            label=f'{cls[:12]} ({roc_data[cls]:.3f})'
        )
    axes[5].plot([0,1],[0,1],'k--',lw=1,alpha=0.5)
    axes[5].set_title('All Classes', fontweight='bold')
    axes[5].legend(loc='lower right', fontsize=7)
    axes[5].grid(alpha=0.3)

    plt.suptitle('ROC Curves — YOLOv11n-cls',
                 fontweight='bold')
    plt.tight_layout()
    plt.savefig(
        f'{results_dir}/roc_curves.png',
        dpi=150, bbox_inches='tight'
    )
    plt.close()
    print("✅ ROC curves saved")

    # ── Metrics summary ──
    mean_auc = np.mean(list(roc_data.values()))
    summary = (
        f"FINAL METRICS SUMMARY\n{'='*50}\n"
        f"Accuracy    : {acc*100:.2f}%\n"
        f"F1 Score    : {f1*100:.2f}%\n"
        f"Mean AUC-ROC: {mean_auc:.4f}\n\n"
        f"Per-class AUC:\n"
    )
    for cls, a in roc_data.items():
        summary += f"  {cls:30s}: {a:.4f}\n"

    print("\n" + summary)
    with open(
        f'{results_dir}/metrics_summary.txt', 'w'
    ) as f:
        f.write(summary)

    print(f"\n✅ All results saved to: {results_dir}")
    return acc, f1, mean_auc


if __name__ == "__main__":
    run_evaluation(
        model_path  = "models/best_model.pt",
        test_path   = "data/new_data_processed/test",
        results_dir = "results"
    )