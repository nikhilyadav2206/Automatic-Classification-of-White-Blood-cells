"""
HemaVision - Training Pipeline (Windows-compatible)
Run: python train.py  (from inside the model/ folder)

Dataset structure:
  HemaVision/data/wbc_dataset/train/ and /val/
    each containing: Neutrophil/ Lymphocyte/ Monocyte/ Eosinophil/ Basophil/ Blast_Malignant/
"""

import os, time, json
import torch, torch.nn as nn
import numpy as np
from pathlib import Path
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import transforms, datasets
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from sklearn.metrics import confusion_matrix
from hemavision_model import HemaVisionModel, CostSensitiveFocalLoss, PENALTY_MATRIX, WBC_CLASSES, NUM_CLASSES

# Always resolve paths relative to this file, not the working directory
BASE_DIR = Path(__file__).resolve().parent.parent  # HemaVision/

CONFIG = {
    "data_dir":   str(BASE_DIR / "data" / "wbc_dataset"),
    "output_dir": str(BASE_DIR / "checkpoints"),
    "epochs": 50,
    "batch_size": 16,        # safe for CPU; increase to 32 if using GPU
    "learning_rate": 1e-4,
    "weight_decay": 1e-5,
    "image_size": 224,
    "num_workers": 0,        # MUST be 0 on Windows
    "focal_gamma": 2.0,
    "focal_alpha": 0.25,
    "early_stopping_patience": 10,
    "pretrained": True,      # set False if weights download hangs
    "log_every": 50,          # batches between progress prints
}

# Force class order — must match WBC_CLASSES in hemavision_model.py
FORCED_CLASS_ORDER = list(WBC_CLASSES)

def get_transforms(phase, sz=224):
    if phase == "train":
        return transforms.Compose([
            transforms.Resize((sz + 32, sz + 32)),
            transforms.RandomCrop(sz),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
    return transforms.Compose([
        transforms.Resize((sz, sz)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


def build_sampler(dataset, blast_idx=None):
    counts = np.bincount([s[1] for s in dataset.samples])
    w = 1.0 / (counts + 1e-6)
    if blast_idx is not None and blast_idx < len(w):
        w[blast_idx] *= 3.0  # 3x weight for Blast class
    sw = [w[l] for _, l in dataset.samples]
    return WeightedRandomSampler(sw, len(sw), replacement=True)


class Trainer:
    def __init__(self, cfg):
        self.cfg = cfg
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Device      : {self.dev}")
        print(f"Data dir    : {cfg['data_dir']}")
        print(f"Output dir  : {cfg['output_dir']}")
        os.makedirs(cfg["output_dir"], exist_ok=True)
        self.model = HemaVisionModel(NUM_CLASSES, pretrained=cfg["pretrained"]).to(self.dev)
        self.model.register_gradcam_hooks()
        self.crit = CostSensitiveFocalLoss(PENALTY_MATRIX, cfg["focal_gamma"], cfg["focal_alpha"])
        self.opt = AdamW([
            {"params": list(self.model.features.parameters()), "lr": cfg["learning_rate"] * 0.1},
            {"params": list(self.model.classifier.parameters()), "lr": cfg["learning_rate"]},
        ], weight_decay=cfg["weight_decay"])
        self.sched = CosineAnnealingWarmRestarts(self.opt, T_0=10, T_mult=2)
        self.hist  = {"train_loss": [], "val_loss": [], "val_acc": [], "blast_recall": []}
        self.best_br  = 0.0
        self.patience = 0

    def load_data(self):
        sz  = self.cfg["image_size"]
        nw  = self.cfg["num_workers"]
        bs  = self.cfg["batch_size"]
        pin = torch.cuda.is_available()  # pin_memory only works with CUDA
        train_dir = os.path.join(self.cfg["data_dir"], "train")
        val_dir   = os.path.join(self.cfg["data_dir"], "val")
        if not os.path.exists(train_dir):
            raise FileNotFoundError(
                f"Train folder not found: {train_dir}\n"
                "  --> Add images to data/wbc_dataset/train/Neutrophil/ etc."
            )
        if not os.path.exists(val_dir):
            raise FileNotFoundError(
                f"Val folder not found: {val_dir}\n"
                "  --> Add images to data/wbc_dataset/val/Neutrophil/ etc."
            )
        tr = datasets.ImageFolder(train_dir, get_transforms("train", sz))
        # Validate and force correct class index order
        if set(tr.classes) != set(FORCED_CLASS_ORDER):
            raise ValueError(
                "Dataset class folders do not match expected classes.\n"
                f"  Found   : {sorted(tr.classes)}\n"
                f"  Expected: {sorted(FORCED_CLASS_ORDER)}"
            )
        old_classes = tr.classes
        new_class_to_idx = {c: i for i, c in enumerate(FORCED_CLASS_ORDER)}
        tr.class_to_idx = new_class_to_idx
        tr.classes = list(FORCED_CLASS_ORDER)
        tr.samples = [(p, new_class_to_idx[old_classes[old_idx]])
                      for p, old_idx in tr.samples]
        tr.targets  = [s[1] for s in tr.samples]

        vl = datasets.ImageFolder(val_dir,   get_transforms("val",   sz))
        if set(vl.classes) != set(FORCED_CLASS_ORDER):
            raise ValueError(
                "Validation class folders do not match expected classes.\n"
                f"  Found   : {sorted(vl.classes)}\n"
                f"  Expected: {sorted(FORCED_CLASS_ORDER)}"
            )
        old_classes = vl.classes
        vl.class_to_idx = new_class_to_idx
        vl.classes = list(FORCED_CLASS_ORDER)
        vl.samples = [(p, new_class_to_idx[old_classes[old_idx]])
                      for p, old_idx in vl.samples]
        vl.targets  = [s[1] for s in vl.samples]

        print(f"Train images : {len(tr)}  |  Val images : {len(vl)}")
        print(f"Class mapping: {tr.class_to_idx}")
        try:
            self.blast_idx = FORCED_CLASS_ORDER.index("Blast_Malignant")
        except ValueError:
            self.blast_idx = None
        self.trl = DataLoader(tr, bs, sampler=build_sampler(tr, self.blast_idx), num_workers=nw, pin_memory=pin)
        self.vll = DataLoader(vl, bs, shuffle=False,             num_workers=nw, pin_memory=pin)

    def run_epoch(self):
        self.model.train(); tot = 0.0
        t_start = time.time()
        for i, (x, y) in enumerate(self.trl, start=1):
            x, y = x.to(self.dev), y.to(self.dev)
            self.opt.zero_grad()
            loss = self.crit(self.model(x), y)
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.opt.step()
            tot += loss.item() * x.size(0)
            if self.cfg["log_every"] and (i % self.cfg["log_every"] == 0):
                elapsed = time.time() - t_start
                print(f"  [train] batch {i:4d}/{len(self.trl)}  loss={loss.item():.4f}  ({elapsed:.1f}s)")
        return tot / len(self.trl.dataset)

    def evaluate(self):
        self.model.eval(); tot, p_all, l_all = 0.0, [], []
        with torch.no_grad():
            for x, y in self.vll:
                x, y = x.to(self.dev), y.to(self.dev)
                lg = self.model(x)
                tot += self.crit(lg, y).item() * x.size(0)
                p_all.extend(lg.argmax(1).cpu().numpy())
                l_all.extend(y.cpu().numpy())
        vl  = tot / len(self.vll.dataset)
        acc = np.mean(np.array(p_all) == np.array(l_all))
        cm  = confusion_matrix(l_all, p_all, labels=list(range(NUM_CLASSES)))
        if self.blast_idx is not None and self.blast_idx < cm.shape[0]:
            br = cm[self.blast_idx][self.blast_idx] / max(cm[self.blast_idx].sum(), 1)
        else:
            br = 0.0
        return vl, acc, br

    def train(self):
        self.load_data()
        print("=" * 55)
        print("  HemaVision Training  (Cost-Sensitive Focal Loss)")
        print("=" * 55)
        for ep in range(1, self.cfg["epochs"] + 1):
            t0 = time.time()
            tl = self.run_epoch()
            vl, acc, br = self.evaluate()
            self.sched.step()
            print(f"Ep[{ep:3d}] TL:{tl:.4f}  VL:{vl:.4f}  Acc:{acc:.4f}  BlastRecall:{br:.4f}  ({time.time()-t0:.1f}s)")
            for k, v in zip(["train_loss","val_loss","val_acc","blast_recall"], [tl, vl, acc, br]):
                self.hist[k].append(v)
            if br > self.best_br:
                self.best_br = br; self.patience = 0
                save_path = os.path.join(self.cfg["output_dir"], "best_model.pth")
                torch.save({"epoch": ep, "state": self.model.state_dict(),
                            "blast_recall": br, "acc": acc}, save_path)
                print(f"  Saved best model  (BlastRecall={br:.4f})")
            else:
                self.patience += 1
                if self.patience >= self.cfg["early_stopping_patience"]:
                    print(f"  Early stopping at epoch {ep}"); break
        json.dump(self.hist,
                  open(os.path.join(self.cfg["output_dir"], "history.json"), "w"), indent=2)
        print(f"\n  Best Blast Recall : {self.best_br:.4f}")
        print(f"  Model saved to    : {self.cfg['output_dir']}/best_model.pth")


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()  # Required on Windows
    Trainer(CONFIG).train()
