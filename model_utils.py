import yaml
import torch
from ultralytics import YOLO
from ga_config import DEVICE

def generate_yolo_yaml(chromosome, output_path="temp_model.yaml"):
    """
    Decodes chromosome into a YOLOv11 YAML file.
    G = [depth_mult, width_mult, p_s2, p_s3, p_s4, c2f_s, head_w, sppf, res]
    """
    (d_mult, w_mult, p_s2, p_s3, p_s4, c2f_s, head_w, sppf_flag, res) = chromosome

    # Official YOLOv11n structure
    yaml_content = {
        'nc': 1,

        'depth_multiple': float(d_mult),
        'width_multiple': float(w_mult),
        'backbone': [
            [-1, 1, 'Conv', [64, 3, 2]],      # 0-P1/2
            [-1, 1, 'Conv', [128, 3, 2]],     # 1-P2/4
            [-1, 2, 'C3k2', [256, False, 0.25]], # 2  (Stage 2)
            [-1, 1, 'Conv', [256, 3, 2]],     # 3-P3/8
            [-1, 2, 'C3k2', [512, False, 0.25]], # 4  (Stage 3)
            [-1, 1, 'Conv', [512, 3, 2]],     # 5-P4/16
            [-1, 2, 'C3k2', [512, True]],      # 6  (Stage 4)
            [-1, 1, 'Conv', [1024, 3, 2]],    # 7-P5/32
            [-1, 2, 'C3k2', [1024, True]],     # 8
            [-1, 1, 'SPPF', [1024, 5]],        # 9
            [-1, 2, 'C3k2', [1024, True]],      # 10 (Replaced C2PSA with C3k2 for stability)
        ],
        'head': [
            [-1, 1, 'nn.Upsample', [None, 2, 'nearest']], # 11
            [[-1, 6], 1, 'Concat', [1]], # 12
            [-1, 2, 'C3k2', [512, False]], # 13

            [-1, 1, 'nn.Upsample', [None, 2, 'nearest']], # 14
            [[-1, 4], 1, 'Concat', [1]], # 15
            [-1, 2, 'C3k2', [256, False]], # 16

            [-1, 1, 'Conv', [256, 3, 2]], # 17
            [[-1, 13], 1, 'Concat', [1]], # 18
            [-1, 2, 'C3k2', [512, False]], # 19

            [-1, 1, 'Conv', [512, 3, 2]], # 20
            [[-1, 10], 1, 'Concat', [1]], # 21
            [-1, 2, 'C3k2', [1024, True]], # 22

            [[16, 19, 22], 1, 'Detect', ['nc']] # 23
        ]
    }


    # Apply stage-wise pruning
    yaml_content['backbone'][2][3][0] = int(yaml_content['backbone'][2][3][0] * (1-p_s2))
    yaml_content['backbone'][4][3][0] = int(yaml_content['backbone'][4][3][0] * (1-p_s3))
    yaml_content['backbone'][6][3][0] = int(yaml_content['backbone'][6][3][0] * (1-p_s4))
    
    # c2f_scale (ratio) for C3k2 layers
    for layer in yaml_content['backbone'] + yaml_content['head']:
        if layer[2] == 'C3k2':
            if len(layer[3]) >= 3:
                layer[3][2] = float(c2f_s)
            else:
                layer[3].append(float(c2f_s))
    
    # head_width scale (for C3k2 layers at indices 19 and 22)
    yaml_content['head'][8][3][0] = int(yaml_content['head'][8][3][0] * head_w)
    yaml_content['head'][11][3][0] = int(yaml_content['head'][11][3][0] * head_w)

    # SPPF removal
    if sppf_flag < 0.5:
        yaml_content['backbone'][9] = [-1, 1, 'Conv', [1024, 1, 1]]

    with open(output_path, 'w') as f:
        yaml.dump(yaml_content, f)
    return output_path

def get_model_flops(yaml_path, imgsz=640):
    try:
        model = YOLO(yaml_path)
        info = model.info() # returns (layers, params, gradients, GFLOPs)
        if info:
            return info[3]
        return float('inf')
    except Exception as e:
        print(f"Error calculating FLOPs: {e}")
        return float('inf')

def get_model_params(yaml_path):
    try:
        model = YOLO(yaml_path)
        info = model.info()
        if info:
            return info[1]
        return 0
    except:
        return 0
