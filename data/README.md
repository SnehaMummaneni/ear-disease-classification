# Dataset

## Structure Required
Organize your dataset as follows before running any code:
data/
├── new_data/
│   ├── train/
│   │   ├── Acute Otitis Media/
│   │   ├── Cerumen Impaction/
│   │   ├── Chronic Otitis Media/
│   │   ├── Myringosclerosis/
│   │   └── Normal/
│   ├── valid/
│   │   └── (same 5 class folders)
│   └── test/
│       └── (same 5 class folders)

## Dataset Statistics
| Split | Images | Classes |
|-------|--------|---------|
| Train | 2,337  | 5       |
| Valid | 293    | 5       |
| Test  | 292    | 5       |
| **Total** | **2,922** | **5** |

## After Preprocessing + Augmentation
| Split | Images |
|-------|--------|
| Train | 11,685 (1 base + 4 augmented per image) |
| Valid | 293    (preprocessing only)             |
| Test  | 292    (preprocessing only)             |

## Classes
1. Acute Otitis Media
2. Cerumen Impaction
3. Chronic Otitis Media
4. Myringosclerosis
5. Normal

## Source
Dataset collected from otoscope imaging.
Not publicly available due to patient privacy.
The `sample_images/` folder contains
2 anonymized samples per class for reference only.

