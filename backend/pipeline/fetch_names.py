"""Map DrugBank IDs to human-readable names and synonyms via PubChem PUG-REST.

Usage: python -m pipeline.fetch_names  (writes data/processed/drug_names.json)
PubChem allows <=5 requests/second; we use 4 workers with retry.
"""
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2] / "data"
URL = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/xref/RegistryID/{}/synonyms/JSON"


def fetch(dbid):
    for attempt in range(4):
        try:
            with urllib.request.urlopen(URL.format(dbid), timeout=30) as r:
                info = json.load(r)["InformationList"]["Information"][0]
                syn = info.get("Synonym", [])
                return dbid, {"name": syn[0].lower() if syn else dbid, "cid": info["CID"],
                              "synonyms": [s.lower() for s in syn[:15]]}
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return dbid, None
            time.sleep(1.5 * (attempt + 1))
        except Exception:
            time.sleep(1.5 * (attempt + 1))
    return dbid, None


def main():
    df = pd.read_csv(ROOT / "raw" / "drugbank_ddi.tab", sep="\t")
    ids = sorted(set(df.ID1) | set(df.ID2))
    out_path = ROOT / "processed" / "drug_names.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = json.loads(out_path.read_text()) if out_path.exists() else {}
    todo = [i for i in ids if i not in done]
    with ThreadPoolExecutor(4) as ex:
        for n, (dbid, rec) in enumerate(ex.map(fetch, todo), 1):
            done[dbid] = rec
            if n % 100 == 0:
                out_path.write_text(json.dumps(done))
                print(n, "/", len(todo), flush=True)
    out_path.write_text(json.dumps(done, indent=0))
    print("named:", sum(1 for v in done.values() if v), "of", len(ids))


if __name__ == "__main__":
    main()
