"""Download the M5 dataset (Walmart item x store daily unit sales from the
M5 Forecasting competition) from Nixtla's public mirror and verify checksum.
Raw data is gitignored; this script rebuilds it."""
import hashlib, urllib.request, zipfile
from pathlib import Path

URL = "https://github.com/Nixtla/m5-forecasts/raw/main/datasets/m5.zip"
EXPECTED_SHA256 = "cc704ba15d6802f8262e6ec7d4c6041e4ad6366a94365e8c84f721e450eed774"

def main():
    data = Path(__file__).parent / "data"
    data.mkdir(exist_ok=True)
    zpath = data / "m5.zip"
    if not zpath.exists():
        print(f"Downloading {URL} ...")
        urllib.request.urlretrieve(URL, zpath)
    digest = hashlib.sha256(zpath.read_bytes()).hexdigest()
    assert digest == EXPECTED_SHA256, f"checksum mismatch: {digest}"
    with zipfile.ZipFile(zpath) as z:
        z.extractall(data)
    print("OK — data ready in", data)

if __name__ == "__main__":
    main()
