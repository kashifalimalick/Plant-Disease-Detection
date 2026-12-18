# Plant Disease Detection

Predicts the **plant** (9 types) and its **disease** (or Healthy) from a leaf photo, using EfficientNet-B0 with transfer learning.

## Folder layout

```
plant_disease/
├── plant_disease_training.ipynb   training + evaluation notebook
├── requirements.txt
├── data/                          dataset (unzip archive.zip here)
├── models/
│   ├── model_3_epoch_cpu.pt       Part A: 3 epochs on CPU
│   ├── model_10_epoch_gpu.pt      Part B: 10 epochs on RTX 4090 (used for prediction)
│   └── *.log, *.history.json      training logs
└── app/                           Flask web app
    ├── app.py
    ├── predictor.py
    └── templates/index.html
```

## Setup on a laptop (no GPU needed)

```bash
python -m venv venv
venv\Scripts\activate            # Windows   (Linux/macOS: source venv/bin/activate)
pip install -r requirements.txt

# put the dataset in data/  (should contain train/ valid/ test/)
#   Windows: right-click archive.zip -> Extract All -> choose the data folder
#   Linux/macOS: unzip archive.zip -d data
```

## Run the notebook

```bash
jupyter notebook plant_disease_training.ipynb
```

- **Part A (Section 7)** trains 3 epochs on the CPU. Expect roughly 1–2 hours on a 4-core laptop.
  Set `CPU_TRAIN_FRACTION = 0.3` in Section 1 to make it about 3× faster.
- **Part B (Section 8)** is the 10-epoch GPU training. Its code is commented out, and the output saved in the
  notebook is the real GPU log. Don't run it on the laptop.
- **Sections 9–10** test the 10-epoch GPU model on the CPU.

## Run the web app

```bash
cd app
python app.py
```
Open http://127.0.0.1:5000, upload a leaf photo, and it shows the plant, the disease and the confidence.

JSON API: `curl -F "image=@leaf.jpg" http://127.0.0.1:5000/api/predict`
