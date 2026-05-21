# evaluation/roc_curves.py
# Plots ROC curves and Precision-Recall curves
# for all 5 ear disease classes

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    roc_curve, auc,
    precision_recall_curve,
    average_precision_score
)
from sklearn.preprocessing import label_binarize


def plot_roc_curves(y_true, y_scores,
                    classes, save_path=None):
    """
    Plots ROC curve for each class + all combined.

    ROC curve plots:
      X axis: False Positive Rate (FPR)
              = FP / (FP + TN)
              = how many healthy wrongly flagged

      Y axis: True Positive Rate (TPR = Recall)
              = TP / (TP + FN)
              = how many sick correctly found

    AUC = area under ROC curve
        = probability model ranks sick patient
          ABOVE healthy patient
        = 1.0 is perfect, 0.5 is random

    Args:
        y_true:    array of true class indices
        y_scores:  array of shape (n_samples, n_classes)
                   softmax probabilities from model
        classes:   list of class names
        save_path: where to save the figure
    """
    y_true_bin = label_binarize(
        y_true, classes=list(range(len(classes)))
    )

    colors   = ['#E74C3C', '#3498DB', '#2ECC71',
                 '#9B59B6', '#F39C12']
    roc_data = {}

    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()

    for i, cls_name in enumerate(classes):
        fpr, tpr, thresholds = roc_curve(
            y_true_bin[:, i], y_scores[:, i]
        )
        roc_auc = auc(fpr, tpr)
        roc_data[cls_name] = roc_auc

        axes[i].plot(
            fpr, tpr,
            color='#2ECC71', lw=2,
            label=f'AUC = {roc_auc:.4f}'
        )
        axes[i].plot(
            [0, 1], [0, 1],
            'k--', lw=1, alpha=0.5,
            label='Random classifier (AUC=0.5)'
        )
        axes[i].fill_between(
            fpr, tpr, alpha=0.1, color='#2ECC71'
        )
        axes[i].set_xlim([0.0, 1.0])
        axes[i].set_ylim([0.0, 1.05])
        axes[i].set_xlabel('False Positive Rate\n'
                           '(wrongly flagged healthy)',
                           fontsize=9)
        axes[i].set_ylabel('True Positive Rate\n'
                           '(correctly found sick)',
                           fontsize=9)
        axes[i].set_title(
            f'{cls_name}\nAUC = {roc_auc:.4f}',
            fontsize=11, fontweight='bold'
        )
        axes[i].legend(loc='lower right', fontsize=8)
        axes[i].grid(alpha=0.3)

    # All classes on one plot
    ax = axes[5]
    for i, (cls_name, color) in enumerate(
            zip(classes, colors)):
        fpr, tpr, _ = roc_curve(
            y_true_bin[:, i], y_scores[:, i]
        )
        roc_auc = auc(fpr, tpr)
        ax.plot(
            fpr, tpr, color=color, lw=2,
            label=f'{cls_name[:15]} '
                  f'(AUC={roc_auc:.3f})'
        )

    ax.plot([0,1],[0,1],'k--',lw=1,alpha=0.5)
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate', fontsize=9)
    ax.set_ylabel('True Positive Rate', fontsize=9)
    ax.set_title('All Classes Combined',
                 fontsize=11, fontweight='bold')
    ax.legend(loc='lower right', fontsize=7)
    ax.grid(alpha=0.3)

    mean_auc = np.mean(list(roc_data.values()))
    plt.suptitle(
        f'ROC Curves — YOLOv11n-cls Ear Disease\n'
        f'Mean AUC = {mean_auc:.4f}',
        fontsize=14, fontweight='bold'
    )
    plt.tight_layout()

    if save_path:
        plt.savefig(
            save_path, dpi=150, bbox_inches='tight'
        )
        print(f"✅ ROC curves saved: {save_path}")

    plt.show()
    return roc_data


def plot_pr_curves(y_true, y_scores,
                   classes, save_path=None):
    """
    Plots Precision-Recall curve for each class.

    PR curve plots:
      X axis: Recall = TP/(TP+FN)
              how many real cases did we find

      Y axis: Precision = TP/(TP+FP)
              of what we flagged, how many were right

    AP = Average Precision = area under PR curve
       = 1.0 is perfect

    PR curve is more informative than ROC when
    classes are imbalanced — for medical imaging
    where disease cases are rarer than normal cases.

    Args:
        y_true:    array of true class indices
        y_scores:  model softmax probabilities
        classes:   list of class names
        save_path: where to save the figure
    """
    y_true_bin = label_binarize(
        y_true, classes=list(range(len(classes)))
    )

    colors  = ['#E74C3C', '#3498DB', '#2ECC71',
                '#9B59B6', '#F39C12']
    pr_data = {}

    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()

    for i, cls_name in enumerate(classes):
        precision, recall, _ = precision_recall_curve(
            y_true_bin[:, i], y_scores[:, i]
        )
        ap = average_precision_score(
            y_true_bin[:, i], y_scores[:, i]
        )
        pr_data[cls_name] = ap

        axes[i].plot(
            recall, precision,
            color='#3498DB', lw=2,
            label=f'AP = {ap:.4f}'
        )
        axes[i].fill_between(
            recall, precision,
            alpha=0.1, color='#3498DB'
        )
        axes[i].set_xlim([0.0, 1.0])
        axes[i].set_ylim([0.0, 1.05])
        axes[i].set_xlabel('Recall\n'
                           '(fraction of cases found)',
                           fontsize=9)
        axes[i].set_ylabel('Precision\n'
                           '(fraction correct when flagged)',
                           fontsize=9)
        axes[i].set_title(
            f'{cls_name}\nAP = {ap:.4f}',
            fontsize=11, fontweight='bold'
        )
        axes[i].legend(loc='lower left', fontsize=8)
        axes[i].grid(alpha=0.3)

    # All classes combined
    ax = axes[5]
    for i, (cls_name, color) in enumerate(
            zip(classes, colors)):
        precision, recall, _ = precision_recall_curve(
            y_true_bin[:, i], y_scores[:, i]
        )
        ap = average_precision_score(
            y_true_bin[:, i], y_scores[:, i]
        )
        ax.plot(
            recall, precision,
            color=color, lw=2,
            label=f'{cls_name[:15]} (AP={ap:.3f})'
        )

    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('Recall', fontsize=9)
    ax.set_ylabel('Precision', fontsize=9)
    ax.set_title('All Classes Combined',
                 fontsize=11, fontweight='bold')
    ax.legend(loc='lower left', fontsize=7)
    ax.grid(alpha=0.3)

    mean_ap = np.mean(list(pr_data.values()))
    plt.suptitle(
        f'Precision-Recall Curves — YOLOv11n-cls\n'
        f'Mean AP = {mean_ap:.4f}',
        fontsize=14, fontweight='bold'
    )
    plt.tight_layout()

    if save_path:
        plt.savefig(
            save_path, dpi=150, bbox_inches='tight'
        )
        print(f"✅ PR curves saved: {save_path}")

    plt.show()
    return pr_data