import os
import argparse
from statistics import mean

import cv2
import numpy as np
import matplotlib.pyplot as plt
from ultralytics import YOLO

def calculate_illumination(image):
    """Calculate the mean illumination of frame (as a gray levels)."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return np.mean(gray)

def detect_faces(image, model):
    """Face detection with calculation of quantity and confidence."""
    results = model(image, classes=[0])  # 'person' class in COCO
    boxes = results[0].boxes
    confidences = [float(box.conf) for box in boxes]
    return len(boxes), confidences

def process_image(image_path, model):
    """Processing of a single image."""
    image = cv2.imread(image_path)
    if image is None:
        return None, None, None
    
    illumination = calculate_illumination(image)
    num_faces, confidences = detect_faces(image, model)
    
    avg_confidence = mean(confidences) if confidences else 0
    return illumination, num_faces, avg_confidence

def run_experiment(dataset_path, model):
    """Launching the experiment over all dataset."""
    illuminations = []
    face_counts = []
    confidences = []
    
    for filename in os.listdir(dataset_path):
        if filename.endswith(('.jpg', '.png', '.jpeg')):
            filepath = os.path.join(dataset_path, filename)
            illum, count, conf = process_image(filepath, model)
            if illum is not None and count > 0:
                illuminations.append(illum)
                face_counts.append(count)
                confidences.append(conf)
    
    return illuminations, face_counts, confidences

def plot_results(illuminations, face_counts, confidences):
    """Results visualization."""
    fig, ax1 = plt.subplots(figsize=(10, 6))
    
    # Plot: illumination vs faces quantity
    ax1.scatter(illuminations, face_counts, alpha=0.6, label='Faces quantity')
    ax1.set_xlabel('Illumination (mean pixel value)')
    ax1.set_ylabel('Quantity of detected faces', color='tab:blue')
    ax1.tick_params(axis='y', labelcolor='tab:blue')
    
    # Second axis: illumination vs confidence
    ax2 = ax1.twinx()
    ax2.scatter(illuminations, confidences, alpha=0.6, color='orange', label='Mean confidence')
    ax2.set_ylabel('Mean confidence of detection', color='orange')
    ax2.tick_params(axis='y', labelcolor='orange')
    
    plt.title('Dependency of face detection from illumination')
    fig.legend(loc='upper left')
    plt.savefig("results_plot.svg")

# Experiment launch
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Input args')
    parser.add_argument('-m', '--model_ckpt', required=True, help="A required path to model checkpoint.")
    parser.add_argument('-d', '--dataset_path', required=True, help="Path to the dataset.")
    args = parser.parse_args()
    # model = args.model_ckpt

    # dataset_path = "/mnt/d2/data_sda/nfs/alosev/datasets/lol_dataset/our485/low"  # Укажите путь к датасету
    model_instance = YOLO(args.model_ckpt)
    illums, counts, confs = run_experiment(args.dataset_path, model_instance)
    plot_results(illums, counts, confs)
