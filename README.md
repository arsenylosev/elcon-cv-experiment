# ElConRus 2026 CV experiment
This project is dedicated to the CV experiment with the faces tracking.

## Project initialization

You will need [uv](https://docs.astral.sh/uv/) for running this project. Clone this repository, navigate to the repository folder and run:

```shell
uv sync
```

The command will install all local dependencies inside `.venv` for project usage. Of course, you can manually create Python venv or Conda environment, and use [pyproject.toml](pyproject.toml) as the input file for `pip` build.

After that, you can work with project.

## Executing experiments (test on images)

When your Python environment is set up, you can run the command:

```shell
uv run python main.py --model_ckpt yolov8n.pt --dataset_path /path/to/dataset
```

The output will be a SVG plot `results_plot.svg`, which contains distribution of files by their face quantity and illumination inside frame.