"""
HemaVision - Model Evaluation
Run: python evaluate.py
"""
import sys
from pathlib import Path
import torch, numpy as np
from torchvision import transforms, datasets
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.append(str(Path(__file__).parent.parent / "model"))
from hemavision_model import HemaVisionModel, NUM_CLASSES, WBC_CLASSES

DATA_DIR = "./data/wbc_dataset/val"
CKPT = "./checkpoints/best_model.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def evaluate():
    tf = transforms.Compose([transforms.Resize((224,224)),transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])
    ds = datasets.ImageFolder(DATA_DIR, tf)
    dl = DataLoader(ds, 32, shuffle=False, num_workers=4)
    model = HemaVisionModel(NUM_CLASSES, pretrained=False).to(DEVICE)
    ckpt = torch.load(CKPT, map_location=DEVICE)
    model.load_state_dict(ckpt["state"]); model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for x,y in dl:
            preds.extend(model(x.to(DEVICE)).argmax(1).cpu().numpy())
            labels.extend(y.numpy())
    print("\n=== HemaVision Evaluation ===")
    print(classification_report(labels, preds, target_names=WBC_CLASSES))
    cm = confusion_matrix(labels, preds)
    br = cm[5][5]/max(cm[5].sum(),1)
    bfpr = sum(cm[i][5] for i in range(5))/max(sum(cm[i].sum() for i in range(5)),1)
    print(f"Blast Recall (Sensitivity): {br:.4f}")
    print(f"Blast False Positive Rate:  {bfpr:.4f}")
    plt.figure(figsize=(9,7))
    sns.heatmap(cm,annot=True,fmt="d",xticklabels=WBC_CLASSES,yticklabels=WBC_CLASSES,cmap="Blues",linewidths=0.5)
    plt.title("HemaVision Confusion Matrix",fontsize=14)
    plt.ylabel("True"); plt.xlabel("Predicted")
    plt.tight_layout(); plt.savefig("./checkpoints/confusion_matrix.png",dpi=150)
    print("Confusion matrix saved to ./checkpoints/confusion_matrix.png")

if __name__=="__main__": evaluate()
