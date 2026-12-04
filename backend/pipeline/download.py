"""Download the raw DrugBank DDI dataset (TDC mirror on Harvard Dataverse)."""
import urllib.request
from pathlib import Path

URL = "https://dataverse.harvard.edu/api/access/datafile/4139573"
OUT = Path(__file__).resolve().parents[2] / "data" / "raw" / "drugbank_ddi.tab"


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if OUT.exists() and OUT.stat().st_size > 1_000_000:
        print("already downloaded:", OUT)
        return
    print("downloading DrugBank DDI dataset…")
    urllib.request.urlretrieve(URL, OUT)
    print("saved", OUT.stat().st_size // 1_000_000, "MB ->", OUT)


if __name__ == "__main__":
    main()
