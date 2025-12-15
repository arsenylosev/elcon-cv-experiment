from statistics import mean

import cv2
import numpy as np

def calculate_img_illumination(image):
    """Calculate the mean illumination of frame (as a gray levels)."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return np.mean(gray)

def calculate_video_illumination(video):
    # Open the video file
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        print("Error: Could not open video.")
        return

    average_illuminations = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Convert the frame to grayscale for luminance estimation
        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Calculate the mean pixel value for the frame
        # cv2.mean() returns a Scalar, we only need the first element (the mean)
        # Alternatively, use numpy.mean()
        mean_illumination = np.mean(gray_frame)
        average_illuminations.append(mean_illumination)

    # Release the video capture object
    cap.release()

    average_illumination = mean(average_illuminations)

    return average_illumination

def detect_faces_img(image, model):
    """Face detection with calculation of quantity and confidence."""
    # 'person' or 'face' class in YOLO (depending on the model)
    results = model(image, classes=[0])
    boxes = results[0].boxes
    confidences = [float(box.conf) for box in boxes]
    return len(boxes), confidences

def detect_faces_video(video, model):
    """Face detection with calculation of quantity and confidence."""
    # 'person' or 'face' class in YOLO (depending on the model)
    results = model(video, classes=[0])
    boxes = results[0].boxes
    confidences = [float(box.conf) for box in boxes]
    return len(boxes), confidences

def process_image(image_path, model):
    """Processing of a single image."""
    image = cv2.imread(image_path)
    if image is None:
        return None, None, None
    
    illumination = calculate_img_illumination(image)
    num_faces, confidences = detect_faces_img(image, model)
    
    avg_confidence = mean(confidences) if confidences else 0
    return illumination, num_faces, avg_confidence

def process_video(video_path, model):
    illumination = calculate_video_illumination(video_path)
    num_faces, confidences = detect_faces_video(video_path, model)
    
    avg_confidence = mean(confidences) if confidences else 0
    return illumination, num_faces, avg_confidence
