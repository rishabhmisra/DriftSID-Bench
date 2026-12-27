#!/usr/bin/env python3
"""
One-command stamper to attach the official arXiv identifier (once submission 8590420 announces)
across:
1. DriftSID-Bench GitHub README.md & croissant.json
2. Hugging Face dataset card (rishabhmisra/driftsid-bench YAML tags: arxiv:XXXX.XXXXX)
3. rishabhmisra.github.io (_data/datasets.yml / datasets/driftsid-bench)
4. whoami (data/datasets.yaml, NOW.md, profiles/researcher-educator.md)

Usage:
  python3 scripts/attach_arxiv_id.py 2701.12345
"""

import re
import subprocess
import sys
import tempfile
from pathlib import Path


def main():
    if len(sys.argv) != 2 or not re.match(r"^\d{4}\.\d{4,5}$", sys.argv[1].strip()):
        print("Usage: python3 scripts/attach_arxiv_id.py <XXXX.XXXXX>  (e.g. 2612.99999 or 2701.01234)")
        sys.exit(1)

    arxiv_id = sys.argv[1].strip()
    arxiv_url = f"https://arxiv.org/abs/{arxiv_id}"
    root = Path("/Users/rishabhmisra/Documents/website")

    # 1. DriftSID-Bench README.md
    ds_readme = root / "DriftSID-Bench" / "README.md"
    if ds_readme.exists():
        txt = ds_readme.read_text(encoding="utf-8")
        if f"arxiv.org/abs/{arxiv_id}" not in txt:
            badge = f"[![arXiv](https://img.shields.io/badge/arXiv-{arxiv_id}-b31b1b.svg)]({arxiv_url})\n"
            txt = badge + txt
            ds_readme.write_text(txt, encoding="utf-8")
            print(f"Stamped {ds_readme}")

    # 2. Hugging Face dataset card YAML tag (triggers official HF Papers <-> Dataset auto-linking!)
    with tempfile.TemporaryDirectory() as td:
        subprocess.run(
            ["hf", "download", "rishabhmisra/driftsid-bench", "README.md", "--repo-type", "dataset", "--local-dir", td],
            check=True,
        )
        hf_rm = Path(td) / "README.md"
        htxt = hf_rm.read_text(encoding="utf-8")
        if f"arxiv:{arxiv_id}" not in htxt:
            htxt = htxt.replace("tags:\n", f"tags:\n  - arxiv:{arxiv_id}\n", 1)
            hf_rm.write_text(htxt, encoding="utf-8")
            subprocess.run(
                [
                    "hf",
                    "upload",
                    "rishabhmisra/driftsid-bench",
                    str(hf_rm),
                    "README.md",
                    "--repo-type",
                    "dataset",
                    "--commit-message",
                    f"Add official arXiv:{arxiv_id} tag",
                ],
                check=True,
            )
            print(f"Uploaded arxiv:{arxiv_id} tag to huggingface.co/datasets/rishabhmisra/driftsid-bench")

    print(f"Done! Remember to add paper_url: {arxiv_url} to rishabhmisra.github.io/_data/datasets.yml and rebuild whoami.")


if __name__ == "__main__":
    main()
