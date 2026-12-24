"""Fetch WikiText-103 (pre-tokenized variant) from HuggingFace and write
train.txt / valid.txt / test.txt in the format Transformer-XL's
data_utils.py expects.

The legacy Salesforce S3 mirror at
  s3.amazonaws.com/research.metamind.io/wikitext/wikitext-103-v1.zip
is no longer publicly readable (403). HuggingFace hosts the *same*
pre-tokenized v1 corpus as Salesforce/wikitext config wikitext-103-v1.
Vocab parity with the published Transformer-XL paper holds because the
content is identical — only the storage format (parquet vs .zip) differs.

Usage:
    python fetch_wt103.py [--out data/wikitext-103]
"""
import argparse
import os

from datasets import load_dataset


def dump_split(split, path):
    # Each row's `text` field is already whitespace-tokenized (matches the
    # legacy `wiki.{train,valid,test}.tokens` content). Write one row per
    # line — the original .tokens files store paragraphs that way too.
    with open(path, "w", encoding="utf-8") as f:
        for row in split:
            f.write(row["text"])
            if not row["text"].endswith("\n"):
                f.write("\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/wikitext-103",
                    help="output directory for train/valid/test.txt")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)

    print("Loading Salesforce/wikitext (wikitext-103-v1) from HuggingFace...")
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-v1")
    print({k: len(v) for k, v in ds.items()})

    for hf_split, fname in [("train", "train.txt"),
                            ("validation", "valid.txt"),
                            ("test", "test.txt")]:
        out = os.path.join(args.out, fname)
        print(f"  writing {out} ...")
        dump_split(ds[hf_split], out)
        size = os.path.getsize(out) / (1024 ** 2)
        print(f"  {fname}: {size:.1f} MB")

    print("Done.")


if __name__ == "__main__":
    main()
