import argparse
import csv
from pathlib import Path
import cv2
import numpy as np


IMAGE_EXTS = {".bmp", ".png", ".jpg", ".jpeg"}
PRESERVE_PROPORTIONS = False

def compute_square_padded_bbox_from_rect(
    x: int,
    y: int,
    w: int,
    h: int,
    img_w: int,
    img_h: int,
    padding_ratio: float = 0.15,
) -> tuple[int, int, int, int]:
    side = max(1, max(w, h)) * (1.0 + padding_ratio)
    cx = x + 0.5 * w
    cy = y + 0.5 * h

    if(PRESERVE_PROPORTIONS):
        xmin = int(round(cx - 0.5 * side))
        ymin = int(round(cy - 0.5 * side))
        xmax = int(round(cx + 0.5 * side))
        ymax = int(round(cy + 0.5 * side))

    else:
        xmin = int(round(x-0.5*padding_ratio*w))
        ymin = int(round(y-0.5*padding_ratio*h))
        xmax = int(round(x+w+0.5*padding_ratio*w))
        ymax = int(round(y+h+0.5*padding_ratio*h))

    if xmin < 0:
        xmax = min(img_w, xmax - xmin)
        xmin = 0
    if ymin < 0:
        ymax = min(img_h, ymax - ymin)
        ymin = 0
    if xmax > img_w:
        xmin = max(0, xmin - (xmax - img_w))
        xmax = img_w
    if ymax > img_h:
        ymin = max(0, ymin - (ymax - img_h))
        ymax = img_h

    xmin = int(max(0, min(img_w - 1, xmin)))
    ymin = int(max(0, min(img_h - 1, ymin)))
    xmax = int(max(xmin + 1, min(img_w, xmax)))
    ymax = int(max(ymin + 1, min(img_h, ymax)))
    return xmin, ymin, xmax, ymax


def detect_skin_bbox(
    bgr: np.ndarray,
    min_area_ratio: float = 0.02,
    padding_ratio: float = 0.15,
) -> tuple[tuple[int, int, int, int] | None, np.ndarray]:
    img_h, img_w, _ = bgr.shape
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)

    # Tunable YCrCb bounds: [Y_min, Cr_min, Cb_min] -> [Y_max, Cr_max, Cb_max]
    lower = np.array([20, 128, 73], dtype=np.uint8)
    upper = np.array([255, 178, 135], dtype=np.uint8)
    mask = cv2.inRange(ycrcb, lower, upper)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, mask

    largest = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(largest)
    if area < (img_w * img_h * min_area_ratio):
        return None, mask

    rx, ry, rw, rh = cv2.boundingRect(largest)
    bbox = compute_square_padded_bbox_from_rect(
        rx, ry, rw, rh, img_w, img_h, padding_ratio=padding_ratio
    )
    return bbox, mask


def run_skin_detection(
    input_dir: Path,
    output_dir: Path,
    padding_ratio: float = 0.15,
    min_area_ratio: float = 0.02,
    save_crops: bool = False,
    crop_size: int = 64,
    max_overlays: int = 200,
) -> None:
    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    files = sorted(
        [p for p in input_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    )
    if not files:
        print(f"No image files found under {input_dir}")
            

    overlays_dir = output_dir / "overlays"
    crops_dir = output_dir / f"crops_{crop_size}x{crop_size}"
    output_dir.mkdir(parents=True, exist_ok=True)
    overlays_dir.mkdir(parents=True, exist_ok=True)
    if save_crops:
        crops_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / "skin_bboxes.csv"
    detected_count = 0
    saved_overlays = 0

    with open(csv_path, "w", newline="", encoding="utf-8") as f_csv:
        writer = csv.writer(f_csv)
        writer.writerow(["file", "rel_path", "detected", "xmin", "ymin", "xmax", "ymax", "width", "height"])

        for img_path in files:
            bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if bgr is None:
                continue

            bbox, _ = detect_skin_bbox(
                bgr, min_area_ratio=min_area_ratio, padding_ratio=padding_ratio
            )
            rel_str = str(img_path.relative_to(input_dir))

            if bbox is not None:
                detected_count += 1
                xmin, ymin, xmax, ymax = bbox
                writer.writerow([
                    img_path.name, rel_str, 1,
                    xmin, ymin, xmax, ymax, xmax - xmin, ymax - ymin
                ])

                if saved_overlays < max_overlays:
                    overlay = bgr.copy()
                    cv2.rectangle(overlay, (xmin, ymin), (xmax, ymax), (0, 255, 0), 2)
                    cv2.putText(
                        overlay,
                        f"[{xmin},{ymin},{xmax},{ymax}]",
                        (xmin, max(14, ymin - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.4,
                        (0, 255, 0),
                        1,
                        cv2.LINE_AA,
                    )
                    cv2.imwrite(str(overlays_dir / f"skin_{img_path.stem}.png"), overlay)
                    saved_overlays += 1

                if save_crops:
                    crop = bgr[ymin:ymax, xmin:xmax]
                    resized = cv2.resize(crop, (crop_size, crop_size), interpolation=cv2.INTER_AREA)
                    label_prefix = img_path.stem.split("_", 1)[0] if "_" in img_path.stem else "UNKNOWN"
                    c_dir = crops_dir / label_prefix
                    c_dir.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(c_dir / f"{img_path.stem}_skinbbox.png"), resized)
            else:
                writer.writerow([img_path.name, rel_str, 0, "", "", "", "", "", ""])

    total = len(files)
    rate = (detected_count / total * 100.0) if total > 0 else 0.0
    print(f"Processed {total} images | Detected skin boxes: {detected_count} ({rate:.1f}%)")
    print(f"CSV saved to: {csv_path}")
    print(f"Overlays saved to: {overlays_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Detect skin contour bounding boxes on ESP32 captures.")
    parser.add_argument("--input", "-i", type=Path, required=True, help="Folder with ESP32 capture images")
    parser.add_argument("--output", "-o", type=Path, default=Path("./skin_bbox_out"), help="Output directory")
    parser.add_argument("--padding", type=float, default=0.15, help="Padding ratio around bounding box")
    parser.add_argument("--min-area", type=float, default=0.02, help="Minimum contour area ratio of frame")
    parser.add_argument("--save-crops", action="store_true", help="Save 64x64 crops organized by label")
    parser.add_argument("--crop-size", type=int, default=64, help="Crop resize dimension")
    parser.add_argument("--max-overlays", type=int, default=200, help="Max overlay images to write")
    args = parser.parse_args()

    run_skin_detection(
        input_dir=args.input,
        output_dir=args.output,
        padding_ratio=args.padding,
        min_area_ratio=args.min_area,
        save_crops=args.save_crops,
        crop_size=args.crop_size,
        max_overlays=args.max_overlays,
    )


if __name__ == "__main__":
    main()