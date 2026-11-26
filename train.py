from argparse import ArgumentParser
import random
from pathlib import Path

import cv2
from ultralytics import YOLO
from ultralytics.data.dataset import YOLODataset
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.utils import colorstr
from ultralytics.utils.torch_utils import de_parallel


PROJECT_DIR = Path(__file__).resolve().parent


class BlurAndLowResolution:
    probability = 0.35

    def __call__(self, labels: dict) -> dict:
        if random.random() >= self.probability:
            return labels

        image = labels["img"]
        height, width = image.shape[:2]
        scale = random.uniform(0.45, 0.85)
        small_size = (max(1, round(width * scale)), max(1, round(height * scale)))
        image = cv2.resize(image, small_size, interpolation=cv2.INTER_AREA)
        image = cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)

        if random.random() < 0.7:
            kernel_size = random.choice((3, 5))
            image = cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)

        labels["img"] = image
        return labels


class BlurRobustDataset(YOLODataset):
    def build_transforms(self, hyp=None):
        transforms = super().build_transforms(hyp)
        if self.augment:
            transforms.insert(-1, BlurAndLowResolution())
        return transforms


class BlurRobustTrainer(DetectionTrainer):
    def build_dataset(self, img_path, mode="train", batch=None):
        stride = max(int(de_parallel(self.model).stride.max() if self.model else 0), 32)
        return BlurRobustDataset(
            img_path=img_path,
            imgsz=self.args.imgsz,
            batch_size=batch,
            augment=mode == "train",
            hyp=self.args,
            rect=self.args.rect or mode == "val",
            cache=self.args.cache or None,
            single_cls=self.args.single_cls or False,
            stride=stride,
            pad=0.0 if mode == "train" else 0.5,
            prefix=colorstr(f"{mode}: "),
            task=self.args.task,
            classes=self.args.classes,
            data=self.data,
            fraction=self.args.fraction if mode == "train" else 1.0,
        )


def main() -> None:
    parser = ArgumentParser(description="Train the blur-robust shoe-brand detector.")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--weights", default="yolov8n.pt")
    parser.add_argument("--name", default="shoe_brand_robust")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume the selected run from its last checkpoint.",
    )
    args = parser.parse_args()

    if args.resume:
        checkpoint = PROJECT_DIR / "runs" / args.name / "weights" / "last.pt"
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Cannot resume; checkpoint not found: {checkpoint}")
        YOLO(str(checkpoint)).train(resume=True, trainer=BlurRobustTrainer)
        return

    data_yaml = PROJECT_DIR / "MSBD_Dataset" / "data.yaml"
    weights = Path(args.weights)
    if not weights.is_absolute():
        weights = PROJECT_DIR / weights
    if not weights.is_file() and args.weights != "yolov8n.pt":
        raise FileNotFoundError(f"Starting weights not found: {weights}")

    model = YOLO(str(weights) if weights.is_file() else args.weights)
    model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        workers=args.workers,
        project=str(PROJECT_DIR / "runs"),
        name=args.name,
        exist_ok=False,
        seed=42,
        optimizer="SGD",
        lr0=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        trainer=BlurRobustTrainer,
    )


if __name__ == "__main__":
    main()
