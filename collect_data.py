"""
Collect training data from two internet sources:
  1. Hendrycks ETHICS dataset (HuggingFace) — 130K+ labeled ethical scenarios
  2. arXiv AI ethics paper abstracts (supplementary, labeled as 'ethics_general')

Output: data/ethics_dataset.csv  (columns: text, label, label_name, source)

Label mapping:
  0 → commonsense
  1 → deontology
  2 → justice
  3 → utilitarianism
  4 → virtue

Usage: python collect_data.py
"""

import os
import time
import requests
import xml.etree.ElementTree as ET
import pandas as pd
from datasets import load_dataset

DATA_DIR = "data"
OUTPUT_FILE = os.path.join(DATA_DIR, "ethics_dataset.csv")

ETHICS_CONFIGS = ["commonsense", "deontology", "justice", "utilitarianism", "virtue"]
LABEL_MAP = {name: idx for idx, name in enumerate(ETHICS_CONFIGS)}

ARXIV_QUERY = "ai+ethics+governance+fairness+accountability+transparency"
ARXIV_MAX_RESULTS = 500
ARXIV_BASE = "https://export.arxiv.org/api/query"


def download_ethics_dataset() -> pd.DataFrame:
    rows = []
    for config in ETHICS_CONFIGS:
        print(f"  Downloading ETHICS/{config}...")
        try:
            ds = load_dataset("hendrycks/ethics", config, trust_remote_code=True)
        except Exception as e:
            print(f"    Warning: could not load {config}: {e}")
            continue

        for split_name, split in ds.items():
            for example in split:
                text = example.get("input", "") or example.get("scenario", "") or ""
                text = text.strip()
                if not text:
                    continue
                rows.append(
                    {
                        "text": text,
                        "label": LABEL_MAP[config],
                        "label_name": config,
                        "source": f"hendrycks_ethics/{split_name}",
                    }
                )
        print(f"    → {sum(1 for r in rows if r['label_name'] == config):,} rows so far for {config}")

    return pd.DataFrame(rows)


def scrape_arxiv_abstracts() -> pd.DataFrame:
    print(f"\n  Scraping up to {ARXIV_MAX_RESULTS} arXiv abstracts...")
    rows = []
    batch = 100
    ns = {"atom": "http://www.w3.org/2005/Atom"}

    for start in range(0, ARXIV_MAX_RESULTS, batch):
        params = {
            "search_query": ARXIV_QUERY,
            "start": start,
            "max_results": batch,
        }
        try:
            resp = requests.get(ARXIV_BASE, params=params, timeout=30)
            resp.raise_for_status()
        except requests.RequestException as e:
            print(f"    Warning: arXiv request failed at offset {start}: {e}")
            break

        root = ET.fromstring(resp.text)
        entries = root.findall("atom:entry", ns)
        if not entries:
            break

        for entry in entries:
            abstract_el = entry.find("atom:summary", ns)
            if abstract_el is None or not abstract_el.text:
                continue
            abstract = abstract_el.text.strip().replace("\n", " ")
            if len(abstract) < 80:
                continue
            rows.append(
                {
                    "text": abstract,
                    "label": -1,          # unlabeled — filtered out before training
                    "label_name": "ethics_general",
                    "source": "arxiv",
                }
            )

        print(f"    → fetched {len(rows)} abstracts so far (offset {start + batch})")
        time.sleep(1)  # be polite to arXiv

    return pd.DataFrame(rows)


def main():
    os.makedirs(DATA_DIR, exist_ok=True)

    print("=== Step 1: Hendrycks ETHICS dataset ===")
    df_ethics = download_ethics_dataset()
    print(f"Total ETHICS rows: {len(df_ethics):,}")

    print("\n=== Step 2: arXiv abstracts ===")
    df_arxiv = scrape_arxiv_abstracts()
    print(f"Total arXiv rows: {len(df_arxiv):,}")

    print("\n=== Step 3: Combining and saving ===")
    df = pd.concat([df_ethics, df_arxiv], ignore_index=True)

    # Quick sanity stats
    print("\nLabel distribution (labeled rows only):")
    labeled = df[df["label"] >= 0]
    for name, grp in labeled.groupby("label_name"):
        print(f"  {name:20s}: {len(grp):>7,}")

    df.to_csv(OUTPUT_FILE, index=False)
    print(f"\nSaved {len(df):,} total rows → {OUTPUT_FILE}")
    print("\nNext step: python train.py")


if __name__ == "__main__":
    main()
