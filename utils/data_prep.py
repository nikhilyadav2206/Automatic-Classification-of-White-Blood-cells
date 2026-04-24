"""
HemaVision - Dataset Preparation Utility

Datasets to download:
  Healthy: Raabin-WBC (raabindata.com), BCCD (github.com/Shenggan/BCCD_Dataset)
  Blast:   ALL-IDB (homes.di.unimi.it/scotti/all/), Chula-WBC-8

Usage: python data_prep.py
"""
import os, shutil, random
from pathlib import Path

CLASSES = ["Neutrophil","Lymphocyte","Monocyte","Eosinophil","Basophil","Blast_Malignant"]
IMAGE_EXTS = {".png",".jpg",".jpeg",".bmp",".tiff"}

def create_dataset_structure(root="./data/wbc_dataset"):
    for split in ["train","val"]:
        for cls in CLASSES:
            Path(f"{root}/{split}/{cls}").mkdir(parents=True,exist_ok=True)
    print(f"[DataPrep] Structure created at {root}")

def split_and_copy(src_dir, cls_name, root="./data/wbc_dataset", train_ratio=0.8, seed=42):
    assert cls_name in CLASSES, f"Unknown class: {cls_name}"
    imgs=[f for f in Path(src_dir).iterdir() if f.suffix.lower() in IMAGE_EXTS]
    random.seed(seed); random.shuffle(imgs)
    n=int(len(imgs)*train_ratio)
    for split,files in [("train",imgs[:n]),("val",imgs[n:])]:
        dst=Path(root)/split/cls_name; dst.mkdir(parents=True,exist_ok=True)
        for f in files: shutil.copy2(f,dst/f.name)
    print(f"[DataPrep] {cls_name}: {n} train / {len(imgs)-n} val")

def print_stats(root="./data/wbc_dataset"):
    print("\n=== Dataset Statistics ===")
    for split in ["train","val"]:
        print(f"\n{split.upper()}:")
        total=0
        for cls in CLASSES:
            p=Path(root)/split/cls
            c=len([f for f in p.glob("*") if f.suffix.lower() in IMAGE_EXTS]) if p.exists() else 0
            tag=" BLAST" if cls=="Blast_Malignant" else ""
            print(f"  {cls:<22} {c:>5}{tag}"); total+=c
        print(f"  {'TOTAL':<22} {total:>5}")

if __name__=="__main__":
    create_dataset_structure()
    print_stats()
    print("\nNext: call split_and_copy(src_dir, class_name) per class, then train.")
