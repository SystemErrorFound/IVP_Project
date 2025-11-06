import os
import shutil
import yaml
import numpy as np
import cv2
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from ultralytics import YOLO

# Paths (adjust before running locally)
DRIVE_ROOT = '/content/drive/My Drive/Safety'
LOCAL_DATASET_PATH = "/content/yolo_dataset_full_from_json"
LOCAL_YAML_PATH = '/content/drive/MyDrive/Safety/dataset.yaml'

# Load class names from YAML (if available)
if os.path.exists(LOCAL_YAML_PATH):
    with open(LOCAL_YAML_PATH, 'r') as f:
        data = yaml.safe_load(f)
    YOLO_CLASS_NAMES = data.get('names', [])
else:
    YOLO_CLASS_NAMES = []

NEW_CLASS_MAP = {
    'car': 'vehicle', 'truck': 'vehicle', 'bus': 'vehicle', 'motorcycle': 'vehicle',
    'person': 'vulnerable_user', 'bicyclist': 'vulnerable_user', 'motorcyclist': 'vulnerable_user',
    'sidewalk': 'pedestrian_zone', 'crosswalk_zebra': 'pedestrian_zone', 'crosswalk_plain': 'pedestrian_zone', 'pedestrian_area': 'pedestrian_zone',
    'curb': 'barrier', 'wall': 'barrier', 'guard_rail': 'barrier',
    'traffic_light': 'traffic_control', 'front': 'traffic_control',
    'road': 'road'
}

def create_pedestrian_dataset(old_dataset_path, new_dataset_path, old_class_list):
    new_class_names = sorted(list(set(NEW_CLASS_MAP.values())))
    os.makedirs(os.path.join(new_dataset_path, 'train/images'), exist_ok=True)
    os.makedirs(os.path.join(new_dataset_path, 'train/labels'), exist_ok=True)
    os.makedirs(os.path.join(new_dataset_path, 'val/images'), exist_ok=True)
    os.makedirs(os.path.join(new_dataset_path, 'val/labels'), exist_ok=True)

    def process_labels(split):
        old_label_dir = os.path.join(old_dataset_path, split, 'labels')
        new_label_dir = os.path.join(new_dataset_path, split, 'labels')
        old_image_dir = os.path.join(old_dataset_path, split, 'images')
        new_image_dir = os.path.join(new_dataset_path, split, 'images')
        if not os.path.exists(old_label_dir):
            return 0
        processed = 0
        img_set = set()
        for label_file in os.listdir(old_label_dir):
            if not label_file.endswith('.txt'):
                continue
            new_lines = []
            with open(os.path.join(old_label_dir, label_file), 'r') as f_in:
                for line in f_in:
                    parts = line.strip().split()
                    if not parts:
                        continue
                    old_class_id = int(parts[0])
                    if old_class_id < 0 or old_class_id >= len(old_class_list):
                        continue
                    old_class_name = old_class_list[old_class_id]
                    if old_class_name in NEW_CLASS_MAP:
                        new_class_name = NEW_CLASS_MAP[old_class_name]
                        new_lines.append(f"{new_class_names.index(new_class_name)} {' '.join(parts[1:])}")
            if new_lines:
                os.makedirs(new_label_dir, exist_ok=True)
                with open(os.path.join(new_label_dir, label_file), 'w') as f_out:
                    f_out.write('\n'.join(new_lines))
                img_set.add(os.path.splitext(label_file)[0] + '.jpg')
                processed += 1
        for img_name in img_set:
            src = os.path.join(old_image_dir, img_name)
            dst = os.path.join(new_image_dir, img_name)
            if os.path.exists(src):
                os.makedirs(new_image_dir, exist_ok=True)
                shutil.copy(src, dst)
        return processed

    train_count = process_labels('train')
    val_count = process_labels('val')
    return train_count, val_count, new_class_names


def verify_filtered_dataset(dataset_dir, class_list, color_map, num_images=3):
    train_img_dir = os.path.join(dataset_dir, 'train/images')
    train_label_dir = os.path.join(dataset_dir, 'train/labels')
    if not os.path.isdir(train_img_dir) or not os.path.isdir(train_label_dir):
        return
    files = [f for f in os.listdir(train_img_dir) if f.lower().endswith(('.jpg', '.png'))]
    if not files:
        return
    selected = np.random.choice(files, min(num_images, len(files)), replace=False)
    for img_name in selected:
        img = cv2.imread(os.path.join(train_img_dir, img_name))
        if img is None:
            continue
        h, w = img.shape[:2]
        label_path = os.path.join(train_label_dir, os.path.splitext(img_name)[0] + '.txt')
        mask_overlay = img.copy()
        used = set()
        if os.path.exists(label_path):
            with open(label_path) as f:
                for line in f:
                    parts = line.strip().split()
                    if not parts: continue
                    cid = int(parts[0])
                    if cid < 0 or cid >= len(class_list):
                        continue
                    cname = class_list[cid]
                    used.add(cname)
        # a simple visualization could be created here if needed


def train_yolo(data_yaml, project_path, run_name, epochs=75, imgsz=640, batch=16, device=0):
    model = YOLO('yolov8s-seg.pt')
    results = model.train(
        data=data_yaml,
        project=project_path,
        name=run_name,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        patience=10,
        save_period=1,
        resume=True
    )
    return results
