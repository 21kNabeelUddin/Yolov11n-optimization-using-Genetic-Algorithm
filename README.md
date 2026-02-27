# YOLO Nano Face Detection Optimization via Genetic Algorithm

This repository contains a specialized framework for **Neural Architecture Search (NAS)** using **Evolutionary Algorithms** to optimize the YOLO Nano model specifically for high-efficiency face detection.

## 🧬 Project Overview

The goal of this project was to move beyond standard models and engineer a "Face Expert" architecture that is significantly lighter and faster while maintaining high accuracy. Using a Genetic Algorithm (GA), we evolved the model's architecture by searching through hundreds of potential designs.

### 🏆 Key Results
Compared to the standard **YOLO11n (Baseline)**:
*   **Computational Complexity**: Reduced from **6.44 GFLOPs** to **2.2 GFLOPs** (**66% Reduction**).
*   **Real-world Speed**: Achieved a **~3x Speedup** in inference latency.
*   **Model Size**: Shrunk from **~2.6M parameters** to **0.58M parameters** (**77% Smaller**).
*   **Accuracy**: Maintains a highly competitive **0.845 mAP50** for face detection.

---

## 🛠️ Repository Structure

| File | Description |
| :--- | :--- |
| `main.py` | Entry point for running the Genetic Algorithm search loop. |
| `ga_optimizer.py` | Core logic for the GA (Selection, Crossover, Mutation). |
| `ga_config.py` | Centralized hyperparameters (Population size, Mutation rates, Search ranges). |
| `model_utils.py` | Converts GA "Genes" into valid YOLO YAML configurations. |
| `fitness.py` | Defines the multi-objective optimization (Accuracy vs. FLOPs). |
| `train_proxy.py` | Fast "Proxy Training" script for ranking candidates during evolution. |
| `baseline_face.py` | Sets the performance benchmark using the standard YOLO11n. |
| `train_final.py` | Production training script for the "Winner" architecture (100 Epochs). |
| `winner_face_yolo.yaml` | The blueprint of the final optimized architecture. |
| `face_data.yaml` | Template for structuring the face detection dataset path. |

---

## 🚀 The Evolutionary Approach

### 1. DNA Encoding
We treat the model as a "Chromosome" where genes control:
*   **Depth & Width**: Scaling the number of layers and neurons.
*   **Pruning**: Strategically removing redundant blocks from the detection head.
*   **Stage-wise Scaling**: Optimizing filters specifically for early vs. late features.

### 2. Survival of the Fittest
1.  **Proxy Training**: Candidates are trained for 3 epochs to verify their learning potential.
2.  **FLOPs Guard**: Architectures that exceed a specific complexity threshold (e.g., 10 G) are instantly disqualified to prevent bloated models.
3.  **Breeding**: The top-performing candidates exchange "DNA" (Crossover) and undergo random mutations to discover more efficient structures.

### 3. Finalization
Once a "Winner" is found, it undergoes a full **100-epoch production training** with Automatic Mixed Precision (AMP) and optimized hyperparameters (AdamW) to reach peak accuracy.

---

## 💻 Setup and Usage

### Prerequisites
*   Python 3.11
*   NVIDIA GPU with CUDA support (Recommended)

### Installation
```bash
pip install -r requirements.txt
```

### Running the Search
To start the evolution process:
```bash
python main.py
```

### Final Training
To train the winning architecture found in `winner_face_yolo.yaml`:
```bash
python train_final.py
```

---
*Created by the Genetic Algorithm Team*
