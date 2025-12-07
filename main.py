import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
from statistics import mean

# Загрузка модели YOLOv8 для детекции лиц (пример)
from ultralytics import YOLO

# Инициализация модели
model = YOLO('yolov8n.pt')  # или специальная модель для лиц

def calculate_illumination(image):
    """Вычисление средней освещённости кадра (в градациях серого)"""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return np.mean(gray)

def detect_faces(image):
    """Детекция лиц с возвратом количества и уверенности"""
    results = model(image, classes=[0])  # класс 'person' в COCO
    boxes = results[0].boxes
    confidences = [float(box.conf) for box in boxes]
    return len(boxes), confidences

def process_image(image_path):
    """Обработка одного изображения"""
    image = cv2.imread(image_path)
    if image is None:
        return None, None, None
    
    illumination = calculate_illumination(image)
    num_faces, confidences = detect_faces(image)
    
    avg_confidence = mean(confidences) if confidences else 0
    return illumination, num_faces, avg_confidence

def run_experiment(dataset_path):
    """Запуск эксперимента по всему датасету"""
    illuminations = []
    face_counts = []
    confidences = []
    
    for filename in os.listdir(dataset_path):
        if filename.endswith(('.jpg', '.png', '.jpeg')):
            filepath = os.path.join(dataset_path, filename)
            illum, count, conf = process_image(filepath)
            if illum is not None and count > 0:
                illuminations.append(illum)
                face_counts.append(count)
                confidences.append(conf)
    
    return illuminations, face_counts, confidences

def plot_results(illuminations, face_counts, confidences):
    """Визуализация результатов"""
    fig, ax1 = plt.subplots(figsize=(10, 6))
    
    # График: освещённость vs количество лиц
    ax1.scatter(illuminations, face_counts, alpha=0.6, label='Количество лиц')
    ax1.set_xlabel('Освещённость (среднее значение пикселя)')
    ax1.set_ylabel('Количество обнаруженных лиц', color='tab:blue')
    ax1.tick_params(axis='y', labelcolor='tab:blue')
    
    # Вторая ось: освещённость vs уверенность
    ax2 = ax1.twinx()
    ax2.scatter(illuminations, confidences, alpha=0.6, color='orange', label='Средняя уверенность')
    ax2.set_ylabel('Средняя уверенность детекции', color='orange')
    ax2.tick_params(axis='y', labelcolor='orange')
    
    plt.title('Зависимость детекции лиц от освещённости')
    fig.legend(loc='upper left')
    plt.savefig("results_plot.svg")

# Запуск эксперимента
if __name__ == "__main__":
    dataset_path = "/mnt/d2/data_sda/nfs/alosev/datasets/lol_dataset/our485/low"  # Укажите путь к датасету
    illums, counts, confs = run_experiment(dataset_path)
    plot_results(illums, counts, confs)
