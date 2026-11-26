from argparse import ArgumentParser
from pathlib import Path

from ultralytics import YOLO


PROJECT_DIR = Path(__file__).resolve().parent


def default_model() -> Path:
    return PROJECT_DIR / "runs" / "shoe_brand" / "weights" / "best.pt"


def main() -> None:
    parser = ArgumentParser(description="Scan an image for shoe brands.")
    parser.add_argument("image", type=Path)
    parser.add_argument("--model", type=Path, default=default_model())
    parser.add_argument("--confidence", type=float, default=0.25)
    args = parser.parse_args()

    if not args.model.is_file():
        raise FileNotFoundError(
            f"Model not found: {args.model}. Train it first with: py -3.13 train.py"
        )
    if not args.image.is_file():
        raise FileNotFoundError(f"Image not found: {args.image}")

    results = YOLO(str(args.model)).predict(
        source=str(args.image),
        conf=args.confidence,
        save=True,
        project=str(PROJECT_DIR / "predictions"),
        name="cli",
    )
    for box in results[0].boxes:
        cls_id = int(box.cls.item())
        print(
            f"{results[0].names[cls_id]} "
            f"{box.conf.item():.1%} "
            f"box={[round(value, 1) for value in box.xyxy[0].tolist()]}"
        )


if __name__ == "__main__":
    main()
