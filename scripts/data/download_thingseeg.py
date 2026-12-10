"""
EEGEYES — Download THINGS-EEG2 Preprocessed EEG (Subjects 01-10) & Image Set from OSF
======================================================================================
Sources:
  - anp5v (Preprocessed EEG): sub-01.zip .. sub-10.zip (~1.07 GB each)
  - y63gw (Image set): image_metadata.npy (0.6 MB), test_images.zip (7.8 MB),
                       training_images.zip (624.7 MB)
"""

import argparse
import zipfile
from pathlib import Path
import requests
from tqdm import tqdm

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "datasets" / "things_eeg2"
DATA_DIR.mkdir(parents=True, exist_ok=True)


def get_osf_files(node_id: str) -> dict[str, str]:
    url = f"https://api.osf.io/v2/nodes/{node_id}/files/osfstorage/?page[size]=50"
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
    parser = argparse.ArgumentParser(description="Download THINGS-EEG2 EEG subjects and images from OSF.")
    parser.add_argument(
        "--subjects",
        nargs="+",
        type=int,
        default=[1],
        help="Subject numbers to download (e.g. --subjects 1 2 3 or --subjects 1..10 via range).",
    )
    parser.add_argument("--all-subjects", action="store_true", help="Download all 10 subjects (01-10).")
    args = parser.parse_args()

    subj_ids = list(range(1, 11)) if args.all_subjects else args.subjects
    subj_zips = [f"sub-{s:02d}.zip" for s in subj_ids]

    print(f"Fetching OSF file links for THINGS-EEG2 (subjects: {', '.join(f'{s:02d}' for s in subj_ids)})...")
    eeg_files = get_osf_files("anp5v")
    img_files = get_osf_files("y63gw")

    targets = [
        (img_files["image_metadata.npy"], DATA_DIR / "image_metadata.npy"),
        (img_files["test_images.zip"], DATA_DIR / "test_images.zip"),
        (img_files["training_images.zip"], DATA_DIR / "training_images.zip"),
    ]
    for zname in subj_zips:
        if zname not in eeg_files:
            raise KeyError(f"{zname} not found in OSF node anp5v")
        targets.append((eeg_files[zname], DATA_DIR / zname))

    for url, dest in targets:
        download_file(url, dest)

    for zname in ["test_images.zip", "training_images.zip", *subj_zips]:
        extract_zip(DATA_DIR / zname, DATA_DIR)

    print(f"\nAll THINGS-EEG2 files ready in: {DATA_DIR}")


if __name__ == "__main__":
    main()

