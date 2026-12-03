import random
import shutil
from pathlib import Path

VOC_DIR = Path("Datasets/Processed/BSLAD_dataset_96x96_RGB_NP_raw")       # <CLASS>/<img...>
ESP32_DIR = Path("Datasets/Processed/crops_96x96") # <CLASS>/<img...>
OUT_DIR = Path("Datasets/Processed/Merged_96x96")

EXTS = {".png", ".jpg", ".jpeg", ".bmp"}
SEED = 42
ESP32_REPEAT = 6  # Repeat ESP32 train samples to boost target-domain weight


def list_images(folder: Path) -> list[Path]:
    if not folder.exists():
        return []
    return sorted([p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in EXTS])


def split_stratified(files: list[Path], rng: random.Random, val_ratio=0.15, test_ratio=0.20):
    items = files.copy()
    rng.shuffle(items)
    n = len(items)
    if n == 0:
        return [], [], []
    if n < 5:
        # Small class fallback: keep at least 1 in test if n >= 3
        n_test = 1 if n >= 3 else 0
        n_val = 1 if n >= 4 else 0
        n_train = max(1, n - n_test - n_val)
        return items[:n_train], items[n_train:n_train + n_val], items[n_train + n_val:]

    n_test = max(1, int(round(n * test_ratio)))
    n_val = max(1, int(round(n * val_ratio)))
    if n_train := n - n_val - n_test:
        if n_train < 1:
            n_val = max(0, n_val - 1)
            n_train = max(1, n - n_val - n_test)
    return items[:n_train], items[n_train:n_train + n_val], items[n_train + n_val:]


def build_merged_dataset():
    rng = random.Random(SEED)
    classes = sorted({p.name for p in ESP32_DIR.iterdir() if p.is_dir()})

    for split in ("train", "val", "test_esp32"):
        for cls in classes:
            (OUT_DIR / split / cls).mkdir(parents=True, exist_ok=True)

    summary = []
    for cls in classes:
        voc_files = list_images(VOC_DIR / cls)
        esp_files = list_images(ESP32_DIR / cls)

        rng.shuffle(voc_files)
        v_val_n = max(1, int(0.15 * len(voc_files))) if len(voc_files) >= 10 else 0
        voc_val = voc_files[:v_val_n]
        voc_train = voc_files[v_val_n:]

        esp_train, esp_val, esp_test = split_stratified(esp_files, rng, val_ratio=0.15, test_ratio=0.20)

        # Copy VOC train & val
        for i, src in enumerate(voc_train):
            shutil.copy2(src, OUT_DIR / "train" / cls / f"voc_{i:04d}_{src.name}")
        for i, src in enumerate(voc_val):
            shutil.copy2(src, OUT_DIR / "val" / cls / f"voc_{i:04d}_{src.name}")

        # Copy ESP32 train (repeated), val, and held-out test
        esp_train_copies = 0
        for rep in range(ESP32_REPEAT):
            for i, src in enumerate(esp_train):
                shutil.copy2(src, OUT_DIR / "train" / cls / f"esp_r{rep}_{i:03d}_{src.name}")
                esp_train_copies += 1

        for i, src in enumerate(esp_val):
            shutil.copy2(src, OUT_DIR / "val" / cls / f"esp_{i:03d}_{src.name}")
        for i, src in enumerate(esp_test):
            shutil.copy2(src, OUT_DIR / "test_esp32" / cls / f"esp_{i:03d}_{src.name}")

        summary.append((cls, len(voc_train), esp_train_copies, len(esp_val), len(esp_test)))

    print(f"{'Class':<5} {'VOC_Tr':<7} {'ESP_Tr(xR)':<11} {'ESP_Val':<8} {'ESP_Test':<8}")
    for row in summary:
        print(f"{row[0]:<5} {row[1]:<7} {row[2]:<11} {row[3]:<8} {row[4]:<8}")


if __name__ == "__main__":
    build_merged_dataset()