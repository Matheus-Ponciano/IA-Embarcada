import os
import xml.etree.ElementTree as ET
from pathlib import Path
from PIL import Image, ImageFilter
import numpy as np

# --- CONFIGURATION ---
RAW_DATA_DIR = "./Datasets/Source/Alfabeto em libras.v6i.voc"         # Folder containing .jpg and .xml files
OUTPUT_DIR = "./Datasets/Processed/cropped_dataset_64x64_RGB"         # Base destination folder organized by class
SUB_DIRS = ["/train", "/test", "/valid"]
TARGET_SIZE = (64, 64)                # Final CNN input resolution
PADDING_RATIO = 0.05                  # Margin around the hand bounding box
CONVERT_GRAYSCALE = False             # True for Grayscale, False for RGB

# --- BMP CAPTURE DATASET CONFIGURATION ---
BMP_RAW_DATA_DIR = "./Datasets/Source/ESP32 Captures"      # Folder containing A_***.bmp files
BMP_OUTPUT_DIR = "./Datasets/Processed/esp32_bmp_64x64_RGB"    # Base output folder organized by label
BMP_SUB_DIRS = [""]                                          # Use [""] for flat folder, or ["/train", "/test", "/valid"]

# --- SKIN MASK TOGGLE ---
ENABLE_SKIN_MASK = True                                     # Toggle True/False for erasing background 


def apply_skin_mask(rgb_img: Image.Image) -> Image.Image:
    """Zeroes non-skin pixels on an RGB PIL image using YCbCr skin thresholds."""
    rgb_ensure = rgb_img.convert("RGB")
    ycbcr_arr = np.asarray(rgb_ensure.convert("YCbCr"), dtype=np.uint8)
    y_ch = ycbcr_arr[:, :, 0]
    cr_ch = ycbcr_arr[:, :, 1]
    cb_ch = ycbcr_arr[:, :, 2]

    skin_bool = (
        (cr_ch >= 103) & (cr_ch <= 193) &
        (cb_ch >= 47) & (cb_ch <= 157) &
        (y_ch >= 35)
    )
    mask_img = Image.fromarray((skin_bool.astype(np.uint8)) * 255, mode="L")
    # Slight dilation helps preserve finger edges and creases
    mask_img = mask_img.filter(ImageFilter.MaxFilter(3))
    mask_bool = np.asarray(mask_img, dtype=np.uint8) > 0

    rgb_arr = np.asarray(rgb_ensure, dtype=np.uint8).copy()
    rgb_arr[~mask_bool] = 0
    return Image.fromarray(rgb_arr, mode="RGB")


def extract_bmp_label(bmp_path: Path) -> str:
    stem = bmp_path.stem
    if "_" in stem:
        prefix = stem.split("_", 1)[0].strip()
        if prefix:
            return prefix
    parent = bmp_path.parent.name.strip()
    return parent if parent else "UNKNOWN"


def process_voc_dataset(subdir="", skin_mask=None):
    use_mask = ENABLE_SKIN_MASK if skin_mask is None else bool(skin_mask)
    raw_path = Path(RAW_DATA_DIR + subdir)
    suffix_tag = "_masked" if use_mask else "_raw"
    out_path = Path(f"{OUTPUT_DIR}{suffix_tag}{subdir}")
    out_path.mkdir(parents=True, exist_ok=True)

    xml_files = list(raw_path.glob("*.xml"))
    if not xml_files:
        print(f"No XML files found in '{raw_path}'.")
        return

    processed_count = 0
    skipped_count = 0

    for xml_file in xml_files:
        try:
            tree = ET.parse(xml_file)
            root = tree.getroot()

            # 1. Resolve image filename from XML
            filename_tag = root.find("filename")
            if filename_tag is None or not filename_tag.text:
                skipped_count += 1
                continue

            img_path = raw_path / filename_tag.text
            if not img_path.exists():
                # Fallback: match XML stem with .jpg
                img_path = xml_file.with_suffix(".jpg")
                if not img_path.exists():
                    print(f"Image not found for {xml_file.name}, skipping.")
                    skipped_count += 1
                    continue

            # Open image once per XML
            with Image.open(img_path) as img:
                img_w, img_h = img.size
                img_rgb = img.convert("RGB")

                # 2. Iterate over all <object> tags in the XML
                objects = root.findall("object")
                for idx, obj in enumerate(objects):
                    label_tag = obj.find("name")
                    bndbox = obj.find("bndbox")
                    if label_tag is None or bndbox is None:
                        continue

                    label = label_tag.text.strip()
                    if label == "D1":  # Remove D1 from Dataset (not of interest)
                        continue
                    if label == "D2":  # Renaming D2 to D
                        label = "D"
                    xmin = int(float(bndbox.find("xmin").text))
                    ymin = int(float(bndbox.find("ymin").text))
                    xmax = int(float(bndbox.find("xmax").text))
                    ymax = int(float(bndbox.find("ymax").text))

                    # 3. Calculate square bounding box + padding
                    # Making the crop square before resizing avoids distorting hand proportions
                    box_w = xmax - xmin
                    box_h = ymax - ymin
                    max_side = max(box_w, box_h)
                    padded_side = int(max_side * (1.0 + PADDING_RATIO))

                    cx = (xmin + xmax) // 2
                    cy = (ymin + ymax) // 2

                    crop_xmin = max(0, cx - padded_side // 2)
                    crop_ymin = max(0, cy - padded_side // 2)
                    crop_xmax = min(img_w, cx + padded_side // 2)
                    crop_ymax = min(img_h, cy + padded_side // 2)

                    # Validate crop dimensions
                    if crop_xmax <= crop_xmin or crop_ymax <= crop_ymin:
                        skipped_count += 1
                        continue

                    # 4. Crop, optionally skin-mask, and resize to 64x64 using LANCZOS
                    cropped_img = img_rgb.crop((crop_xmin, crop_ymin, crop_xmax, crop_ymax))
                    if use_mask:
                        cropped_img = apply_skin_mask(cropped_img)
                    resized_img = cropped_img.resize(TARGET_SIZE, Image.Resampling.LANCZOS)
                    if CONVERT_GRAYSCALE:
                        resized_img = resized_img.convert("L")

                    # 5. Save into class subdirectory (e.g., cropped_dataset_64x64_raw/train/A/...)
                    class_dir = out_path / label
                    class_dir.mkdir(parents=True, exist_ok=True)

                    out_filename = f"{xml_file.stem}_obj{idx}.png"
                    resized_img.save(class_dir / out_filename)
                    processed_count += 1

        except Exception as e:
            print(f"Error processing {xml_file.name}: {e}")
            skipped_count += 1

    print(
        f"Done VOC (skin_mask={use_mask})! Saved {processed_count} cropped images to "
        f"'{out_path}'. (Skipped: {skipped_count})"
    )


def process_bmp_dataset(subdir="", skin_mask=None):
    use_mask = ENABLE_SKIN_MASK if skin_mask is None else bool(skin_mask)
    raw_path = Path(BMP_RAW_DATA_DIR + subdir)
    suffix_tag = "_masked" if use_mask else "_raw"
    out_path = Path(f"{BMP_OUTPUT_DIR}{suffix_tag}{subdir}")
    out_path.mkdir(parents=True, exist_ok=True)

    bmp_files = sorted(
        [p for p in raw_path.rglob("*") if p.is_file() and p.suffix.lower() == ".bmp"]
    )
    if not bmp_files:
        print(f"No .bmp files found in '{raw_path}'.")
        return

    processed_count = 0
    skipped_count = 0
    per_class_counts: dict[str, int] = {}

    for bmp_file in bmp_files:
        try:
            with Image.open(bmp_file) as img:
                work_img = img.convert("RGB")
                if use_mask:
                    work_img = apply_skin_mask(work_img)

                resized_img = work_img.resize(TARGET_SIZE, Image.Resampling.LANCZOS)
                if CONVERT_GRAYSCALE:
                    resized_img = resized_img.convert("L")

                label = extract_bmp_label(bmp_file)
                class_dir = out_path / label
                class_dir.mkdir(parents=True, exist_ok=True)

                idx = per_class_counts.get(label, 0) + 1
                per_class_counts[label] = idx
                out_filename = f"{label}_{idx:04d}.png"
                resized_img.save(class_dir / out_filename)
                processed_count += 1
        except Exception as e:
            print(f"Error processing {bmp_file.name}: {e}")
            skipped_count += 1

    print(
        f"Done BMP (skin_mask={use_mask})! Saved {processed_count} images across "
        f"{len(per_class_counts)} classes to '{out_path}'. (Skipped: {skipped_count})"
    )


if __name__ == "__main__":
    for sd in SUB_DIRS:
        process_voc_dataset(sd, skin_mask=ENABLE_SKIN_MASK)

    for sd in BMP_SUB_DIRS:
        process_bmp_dataset(sd, skin_mask=ENABLE_SKIN_MASK)