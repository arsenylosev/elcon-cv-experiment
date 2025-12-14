from statistics import mean

import cv2
import numpy as np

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
