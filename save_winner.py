
from model_utils import generate_yolo_yaml, get_model_flops, get_model_params
import json

# Best chromosome from logs
best_chromosome = [0.2553512388476792, 0.10524886234599333, 0.11855214051711897, 0.21296896688988357, 0.2619548123956741, 0.633638645774323, 0.36754349144007425, 0, 640]

winner_yaml = "winner_face_yolo.yaml"
generate_yolo_yaml(best_chromosome, winner_yaml)

flops = get_model_flops(winner_yaml, imgsz=640)
params = get_model_params(winner_yaml)

print(f"--- Winner Architecture Stats ---")
print(f"YAML Saved to: {winner_yaml}")
print(f"GFLOPs: {flops:.4f}")
print(f"Params: {params:,}")
print(f"-------------------------------")
