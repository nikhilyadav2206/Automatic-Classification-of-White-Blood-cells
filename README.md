# Automatic-Classification-of-White-Blood-cells

## Overview
A Clinical Risk-Aware AI that classifies WBC types + Blast/Malignant cells using Cost-Sensitive Focal Loss with a 100x penalty for Blast to Healthy misclassification.

## Classes
- Neutrophil, Lymphocyte, Monocyte, Eosinophil, Basophil (Healthy - LOW RISK)
- Blast/Malignant (CRITICAL)

## Penalty Matrix
| True/Predicted | Healthy | Blast |
|---|---|---|
| Healthy | 1x | 10x |
| Blast | 100x CRITICAL | - |

## Project Structure
    model/hemavision_model.py   ResNet-50 + Cost-Sensitive Focal Loss
    model/train.py              Training pipeline
    backend/app.py              FastAPI inference server
    backend/requirements.txt    Python dependencies
    frontend/src/App.jsx        React 3-panel dashboard UI
    utils/data_prep.py          Dataset organization
    utils/evaluate.py           Model evaluation
    data/wbc_dataset/           Place your images here

## Quick Start

### 1. Install backend
    cd backend && pip install -r requirements.txt

### 2. Prepare data
Healthy cells: Raabin-WBC (raabindata.com), BCCD (github.com/Shenggan/BCCD_Dataset)
Blast cells:   ALL-IDB (homes.di.unimi.it/scotti/all/), Chula-WBC-8
    cd utils && python data_prep.py
    python -c "from data_prep import split_and_copy; split_and_copy('path/imgs', 'Neutrophil')"

### 3. Train
    cd model && python train.py
    # Saves to checkpoints/best_model.pth (optimizes Blast Recall)

### 4. Start backend
    cd backend && uvicorn app:app --host 0.0.0.0 --port 8000

### 5. Start frontend
    cd frontend && npm install && npm start

## API Endpoints
- GET  /            API info
- GET  /health      Server status
- POST /classify    Classify a WBC image (returns risk, probs, grad-cam)
- GET  /penalty_matrix  View clinical penalty matrix

## Model Architecture
- Backbone: ResNet-50 (pretrained ImageNet)
- Loss: Cost-Sensitive Focal Loss (gamma=2, alpha=0.25, penalty[Blast->Healthy]=100)
- Training: AdamW + CosineAnnealingWarmRestarts + WeightedRandomSampler
- XAI: Grad-CAM on last conv layer

## UI Features
- Drag and drop blood smear upload
- Running Cost-Sensitive Analysis animation
- 3-Panel Results Dashboard
- Dynamic Green (LOW) / Flashing Red (CRITICAL) risk alerts

## Disclaimer
For research and clinical decision support only. Not a replacement for professional diagnosis.
