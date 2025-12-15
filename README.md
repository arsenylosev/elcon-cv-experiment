# ElConRus 2026 CV experiment (Low Light Face Detection)
This project is dedicated to the CV experiment with the faces tracking in low light environments.

## Prerequisites:

- Installed Python/uv for managing virtual environment, [Conda](https://anaconda.org/) is also an option;
- Cloned repository of this project;
- A separate checkpoint for YOLO named `yolov8n-face.pt`, trained on human faces (for face detection), placed in the root of the repository and avaliable in [this repository](https://github.com/YapaLab/yolo-face).

> **Hint!** You can directly download this checkpoint by running download with `wget`:

```shell
wget "https://github.com/YapaLab/yolo-face/releases/download/v0.0.0/yolov8n-face.pt"
```

## Project initialization

You will need [uv](https://docs.astral.sh/uv/) for running this project. Clone this repository, navigate to the repository folder and run:

```shell
uv sync
```

The command will install all local dependencies inside `.venv` for project usage. Of course, you can manually create Python venv or Conda environment, and use [pyproject.toml](pyproject.toml) as the input file for `pip` build.

After that, you can work with project.

## Executing experiments

The testing was performed on both images and video files. For easier reproducing, the scripts were separated.

### Testing dataset from images

When your Python environment is set up, you can run the command:

```shell
uv run python pictures_main.py --model_ckpt yolov8n-face.pt --dataset_path /path/to/dataset
```

The output will be a PNG plot `results_plot.png`, which contains distribution of files by their face quantity and illumination inside images.

### Testing dataset from videos

If you are interested in videos testing, run the command:

```shell
uv run python videos_main.py --model_ckpt yolov8n-face.pt --dataset_path /path/to/dataset
```

The output will also be saved to `results_plot.png`, as for images.

#### Individual testing of YOLO model

If you need to test individual file, use this command. The output will be saved to *runs* directory inside the project.

```shell
uv run yolo detect predict model=yolov8n-face.pt source=/path/to/your/image-or-video
```
