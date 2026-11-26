import io
from pathlib import Path
from typing import TypedDict

import streamlit as st
import torch
from PIL import Image, ImageDraw, ImageFont
from torchvision.ops import batched_nms
from ultralytics import YOLO


PROJECT_DIR = Path(__file__).resolve().parent
CLASS_NAMES = [
    "361",
    "adidas",
    "anta",
    "asics",
    "erke",
    "lining",
    "nb",
    "nike",
    "saucony",
    "xtep",
]
CLASS_IDS = {name: index for index, name in enumerate(CLASS_NAMES)}
CLASS_COLORS = [
    (230, 57, 70),
    (29, 100, 220),
    (42, 157, 143),
    (244, 162, 97),
    (131, 56, 236),
    (0, 150, 136),
    (255, 0, 110),
    (58, 134, 255),
    (251, 133, 0),
    (106, 153, 78),
]


class Detection(TypedDict):
    brand: str
    class_id: int
    confidence: float
    bounding_box: list[float]


@st.cache_resource
def load_models(model_paths: tuple[str, ...]) -> list[YOLO]:
    missing = [path for path in model_paths if not Path(path).is_file()]
    if missing:
        raise FileNotFoundError(f"Model checkpoint not found: {missing[0]}")
    return [YOLO(path) for path in model_paths]


def predict_ensemble(
    models: list[YOLO],
    image: Image.Image,
    confidence: float,
    image_size: int,
) -> list[Detection]:
    detections: list[Detection] = []
    for model in models:
        result = model.predict(
            source=image,
            conf=confidence,
            imgsz=image_size,
            verbose=False,
        )[0]
        for box in result.boxes:
            class_id = int(box.cls.item())
            brand = str(result.names[class_id]).casefold()
            if brand not in CLASS_IDS:
                raise ValueError(f"Checkpoint returned an unsupported brand: {brand}")
            detections.append(
                {
                    "brand": brand,
                    "class_id": CLASS_IDS[brand],
                    "confidence": float(box.conf.item()),
                    "bounding_box": [float(value) for value in box.xyxy[0].tolist()],
                }
            )

    if not detections:
        return []

    boxes = torch.tensor([item["bounding_box"] for item in detections], dtype=torch.float32)
    scores = torch.tensor([item["confidence"] for item in detections], dtype=torch.float32)
    class_ids = torch.tensor([item["class_id"] for item in detections], dtype=torch.int64)
    keep = batched_nms(boxes, scores, class_ids, iou_threshold=0.55).tolist()
    return sorted(
        [detections[index] for index in keep],
        key=lambda item: float(item["confidence"]),
        reverse=True,
    )


def draw_detections(image: Image.Image, detections: list[Detection]) -> Image.Image:
    blue_layer = Image.new("RGB", image.size, (35, 105, 235))
    tinted_background = Image.blend(image, blue_layer, 0.18)
    background_mask = Image.new("L", image.size, 255)
    mask_draw = ImageDraw.Draw(background_mask)
    boxes = [item["bounding_box"] for item in detections]
    for box in boxes:
        mask_draw.rectangle(tuple(round(value) for value in box), fill=0)

    output = Image.composite(tinted_background, image, background_mask)
    draw = ImageDraw.Draw(output)
    font = ImageFont.load_default()
    line_width = max(3, round(min(image.size) / 180))
    for detection in detections:
        box = tuple(round(value) for value in detection["bounding_box"])
        color = CLASS_COLORS[int(detection["class_id"])]
        draw.rectangle(box, outline=color, width=line_width)
        label = f"{str(detection['brand']).upper()} {float(detection['confidence']):.0%}"
        text_bounds = draw.textbbox((0, 0), label, font=font)
        text_width = text_bounds[2] - text_bounds[0]
        text_height = text_bounds[3] - text_bounds[1]
        label_top = max(0, box[1] - text_height - 8)
        draw.rectangle(
            (box[0], label_top, box[0] + text_width + 10, label_top + text_height + 6),
            fill=color,
        )
        draw.text((box[0] + 5, label_top + 2), label, fill="white", font=font)
    return output


st.set_page_config(page_title="Shoe Brand Scanner", layout="wide")
st.title("Shoe Brand Scanner")
st.caption("Upload a photo to detect a shoe brand with the locally trained model.")
st.info(
    "This model recognizes 10 shoe brands and their locations. Its training labels "
    "do not identify exact shoe models, materials, or product specifications."
)

confidence = st.sidebar.slider("Detection confidence", 0.05, 0.95, 0.25, 0.05)
image_size = st.sidebar.select_slider(
    "Scan detail",
    options=[640, 800, 960],
    value=640,
    help="Higher sizes may help with small visual clues but run more slowly.",
)
model_paths = tuple(
    str(path)
    for path in sorted(
        (PROJECT_DIR / "runs").glob("shoe_brand*/weights/best.pt"),
        key=lambda path: path.parent.parent.name,
    )
)
if model_paths:
    st.sidebar.subheader("Ensemble")
    st.sidebar.caption("Combining all available best.pt checkpoints:")
    for model_path in model_paths:
        st.sidebar.write(f"- {Path(model_path).parents[1].name}")
    st.sidebar.warning(
        "Every available checkpoint is included, including partially trained runs; "
        "this can add false detections and makes scans slower."
    )
else:
    st.sidebar.warning("No best.pt checkpoints found under runs\\shoe_brand*.")

uploaded = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png", "webp"])

if uploaded:
    image = Image.open(io.BytesIO(uploaded.getvalue())).convert("RGB")
    with st.expander("Preview uploaded image", expanded=False):
        preview = image.copy()
        preview.thumbnail((560, 420))
        st.image(preview, caption="Original image", use_container_width=True)

    if st.button("Scan shoe", type="primary"):
        try:
            if not model_paths:
                raise FileNotFoundError("No best.pt checkpoints were found under the runs folder.")
            models = load_models(model_paths)
            detections = predict_ensemble(models, image, confidence, image_size)
            annotated = draw_detections(image, detections)
            annotated.thumbnail((720, 540))

            original_preview = image.copy()
            original_preview.thumbnail((720, 540))
            original_column, result_column = st.columns(2, gap="large")
            with original_column:
                st.image(original_preview, caption="Original", use_container_width=True)
            with result_column:
                st.image(annotated, caption="Color-coded detections", use_container_width=True)
            st.caption("Translucent blue marks image areas outside all detected shoe boxes.")

            if detections:
                st.subheader("Results")
                for start in range(0, len(detections), 3):
                    row = st.columns(min(3, len(detections) - start))
                    for column, detection in zip(row, detections[start : start + 3]):
                        column.metric(
                            label="Detected brand",
                            value=detection["brand"].upper(),
                            delta=f"{float(detection['confidence']):.1%} confidence",
                        )
                        column.caption(
                            "Box: "
                            f"{[round(value, 1) for value in detection['bounding_box']]}"
                        )
            else:
                st.warning("No shoe brand was detected. Try a clearer image or lower the confidence.")
        except FileNotFoundError as error:
            st.error(str(error))
