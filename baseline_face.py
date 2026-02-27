import os
from ultralytics import YOLO

import ga_config as config

def measure_face_baseline():
    """
    Trains standard YOLO11n on the face dataset for PROXY_EPOCHS to get baseline mAP50.
    """
    print(f"Establishing baseline for standard YOLO11n architecture...")
    print(f"Dataset: {config.DATA_CONFIG}")
    print(f"Epochs: {config.PROXY_EPOCHS}")
    
    # 1. Initialize model (80-class COCO weights)
    model = YOLO(config.BASELINE_MODEL)
    
    # 2. Train for proxy epochs to see what vanilla architecture can do
    results = model.train(
        data=config.DATA_CONFIG,
        epochs=config.PROXY_EPOCHS,
        imgsz=config.IMG_SIZE,
        batch=config.BATCH_SIZE,
        device=config.DEVICE,
        plots=False
    )
    
    # 3. Capture best mAP50
    map50 = results.results_dict['metrics/mAP50(B)']
    
    # 4. Get FLOPs
    info = model.info()
    flops = info[3]
    
    print("\n--- FACE BASELINE RESULTS ---")
    print(f"Baseline mAP50 (after {config.PROXY_EPOCHS} epochs): {map50:.4f}")
    print(f"Baseline FLOPs: {flops:.4f} GFLOPs")
    print("\nPLEASE UPDATE ga_config.py with these values:")
    print(f"BASELINE_MAP50 = {map50:.4f}")
    print(f"BASELINE_FLOPS = {flops:.4f}")


if __name__ == "__main__":
    if os.path.exists(config.DATA_CONFIG):
        measure_face_baseline()
    else:
        print(f"Error: {config.DATA_CONFIG} not found. Please run setup_face_data.py first.")
