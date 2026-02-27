
from ultralytics import YOLO
import os

# 1. Path Configuration
YAML_PATH = "winner_face_yolo.yaml"
DATA_PATH = "face_data.yaml"
PROJECT_NAME = "face_optimization"
RUN_NAME = "final_training_winner"

def train_final():
    # 2. Initialize Model from the Blueprint (Random Weights)
    # We train from scratch because the architecture is custom-evolved
    model = YOLO(YAML_PATH)

    print(f"--- Starting Final Production Training ---")
    print(f"Architecture: {YAML_PATH}")
    print(f"Goal: 100 Epochs, High Accuracy, Lightweight Inference")

    # 3. Optimization Parameters
    # We use AdamW with a tuned learning rate for high-stability training
    results = model.train(
        data=DATA_PATH,
        epochs=100,
        imgsz=640,
        batch=16,          # Optimized for RTX 4060
        device=0,          # CUDA
        project=PROJECT_NAME,
        name=RUN_NAME,
        optimizer='AdamW',
        lr0=0.002,         # Standard tuned start
        cos_lr=True,       # Cosine learning rate scheduler
        amp=True,          # Mixed Precision (64-bit -> 16-bit where possible)
        patience=20,       # Early stopping if no improvement for 20 epochs
        save=True,         # Keep checkpoints
        val=True,          # Validate at each epoch
        exist_ok=True,
        plots=True         # Generate PR curves and confusion matrices
    )

    print(f"--- Training Complete ---")
    print(f"Best Weights stored at: {PROJECT_NAME}/{RUN_NAME}/weights/best.pt")

if __name__ == "__main__":
    train_final()
