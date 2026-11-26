# Shoe Brand Detector

A YOLOv8-based detector for 10 running-shoe brands:
**361, Adidas, Anta, ASICS, Erke, Li-Ning, New Balance, Nike, Saucony, and Xtep.**

> Upload a shoe photo and the model draws a bounding box around it and predicts the brand.

---

## ⚠️ Dataset Setup (Required before training)

The dataset is **not included** in this repository. Download it from Zenodo:

👉 **[MSBD: Marathon Shoe Brand Dataset for YOLOv8-based Detection](https://zenodo.org/records/21398772)**

After downloading, extract it so your folder structure looks like this:

```text
MSBD_Dataset/
  images/
    train/
    val/
  labels/
    train/
    val/
```

Place the `MSBD_Dataset/` folder in the **root of this project** (same level as `train.py`).

> The dataset contains labeled bounding boxes for 10 shoe brands, ready for YOLOv8 training.

---

## Setup

```powershell
py -3.13 -m pip install -r requirements.txt
```

## Train

```powershell
py -3.13 train.py --epochs 100 --batch 8 --imgsz 640 --device 0
```

Use `--device cpu` if no CUDA-enabled GPU is available.

Training now adds randomized downsampling and Gaussian blur to some training
images. Validation images remain unmodified. The new run is saved separately
under `runs/shoe_brand_robust/`, so the existing `runs/shoe_brand/` weights are
preserved. If that run name already exists, Ultralytics creates a numbered run.

For small visible brand clues, a larger image size can help when the source image
still contains enough detail:

```powershell
py -3.13 train.py --epochs 100 --batch 4 --imgsz 960 --device cpu
```

Higher image sizes take longer and use more memory. They cannot restore detail
lost to severe blur or low resolution.

To resume an interrupted robust run, use its run name:

```powershell
py -3.13 train.py --resume --name shoe_brand_robust
```

For a faster CPU fine-tuning run, start from the completed shoe-brand model at
640px instead of training from scratch at 960px:

```powershell
py -3.13 train.py --weights runs\shoe_brand\weights\best.pt --epochs 5 --batch 4 --imgsz 640 --workers 2 --device cpu --name shoe_brand_fast
```

This creates a separate run and preserves earlier checkpoints. Lower image sizes
and fewer workers can improve CPU throughput, but 640px may provide less detail
for tiny logos than 960px. The computer's current PyTorch setup does not detect a
CUDA GPU; a compatible NVIDIA GPU is the main way to substantially accelerate
training.

## Command-line prediction

```powershell
py -3.13 predict.py "C:\path\to\shoe.jpg" --confidence 0.25
```

## Web app

```powershell
py -3.13 -m streamlit run app.py
```

Open the local URL printed by Streamlit, upload an image, and click **Scan shoe**.
The app runs the trained detector locally and does not send images to a cloud API.
It combines every available `runs\shoe_brand*\weights\best.pt` checkpoint at
inference time and removes overlapping same-brand boxes. This is an inference
ensemble, not a merge of model weights, and takes longer than using one model.
The blue tint marks image areas outside the detected shoe boxes; it is not a
segmentation mask.

An ensemble can be less accurate if some included checkpoints are weak or only
partially trained. Compare its results against each checkpoint's validation
metrics before relying on it.

## What the model knows and how to improve it

The dataset labels provide bounding boxes and one of 10 shoe brands. The model
can predict those brands on new photos, but it has not been trained to identify
exact shoe models, materials, price, or other product specifications.
The boxes mark whole shoes, not logos, so the model is not a dedicated logo
detector. Blur/downsampling augmentation and larger input sizes may help classify
shoes when brand cues are still visible.

To improve results on real-world photos, add varied examples of the photos it
currently misses (angles, backgrounds, lighting, blur, and shoe styles) with
correct YOLO bounding-box labels. Keep validation and test images separate from
training images, then train on the expanded dataset. More epochs alone will not
teach details that are absent from the labels.
