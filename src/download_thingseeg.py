"""
EEGEYES — Download THINGS-EEG2 Subject 1 Preprocessed EEG & Image Set from OSF
============================================================================
Sources:
  - anp5v (Preprocessed EEG): sub-01.zip (~1.02 GB)
  - y63gw (Image set): image_metadata.npy (0.6 MB), test_images.zip (7.8 MB),
                       training_images.zip (624.7 MB)
"""

import zipfile
from pathlib import Path
import requests
from tqdm import tqdm

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "datasets" / "things_eeg2"
DATA_DIR.mkdir(parents=True, exist_ok=True)


def get_osf_files(node_id: str) -> dict[str, str]:
    url = f"https://api.osf.io/v2/nodes/{node_id}/files/osfstorage/"
    resp = requests.get(url, timeout=20).json()
    return {item["attributes"]["name"]: item["links"]["download"] for item in resp.get("data", [])}


def download_file(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 1000:
        print(f"  [skip] {dest.name} already exists ({dest.stat().st_size / 1e6:.1f} MB)")
        return
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        with open(dest, "wb") as f, tqdm(total=total, unit="B", unit_scale=True, desc=dest.name) as bar:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
                    bar.update(len(chunk))


def extract_zip(zip_path: Path, out_dir: Path) -> None:
    marker = out_dir / f".extracted_{zip_path.stem}"
    if marker.exists():
        print(f"  [skip] {zip_path.name} already extracted")
        return
    print(f"  [unzip] {zip_path.name} -> {out_dir}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(out_dir)
    marker.touch()


def main() -> None:
    print("Fetching OSF file links for THINGS-EEG2...")
    eeg_files = get_osf_files("anp5v")
    img_files = get_osf_files("y63gw")

    targets = [
        (img_files["image_metadata.npy"], DATA_DIR / "image_metadata.npy"),
        (img_files["test_images.zip"], DATA_DIR / "test_images.zip"),
        (img_files["training_images.zip"], DATA_DIR / "training_images.zip"),
        (eeg_files["sub-01.zip"], DATA_DIR / "sub-01.zip"),
    ]

    for url, dest in targets:
        download_file(url, dest)

    for zname in ["test_images.zip", "training_images.zip", "sub-01.zip"]:
        extract_zip(DATA_DIR / zname, DATA_DIR)

    print("\nAll THINGS-EEG2 Subject 1 files ready in:", DATA_DIR)


if __name__ == "__main__":
    main()

