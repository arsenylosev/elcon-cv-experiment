from pathlib import Path
import argparse

from ultralytics import YOLO

from src.cv_utils import process_image
from src.plotting import plot_results

def run_experiment(dataset_path, model):
    """Launching the experiment over all dataset."""
    illuminations = []
    face_counts = []
    confidences = []
    
    dataset_path = Path(dataset_path)
    all_pictures = list(dataset_path.rglob("*.png")) # find all PNG images in folder
    needy_pictures = all_pictures[:100] # leave only 100 images for test
    for filepath in needy_pictures:
        illum, count, conf = process_image(filepath, model)
        if illum is not None and count > 0:
            illuminations.append(illum)
            face_counts.append(count)
            confidences.append(conf)
    
    return illuminations, face_counts, confidences

# Experiment launch
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Input args')
    parser.add_argument('-m', '--model_ckpt', required=True, help="A required path to model checkpoint.")
    parser.add_argument('-d', '--dataset_path', required=True, help="Path to the dataset.")
    args = parser.parse_args()

    model_instance = YOLO(args.model_ckpt)
    illums, counts, confs = run_experiment(args.dataset_path, model_instance)
    plot_results(illums, counts, confs)
