#!/usr/bin/env python3
"""
One-command stamper to attach the official arXiv identifier (once submission 8590420 announces)
across all 4 canonical repositories:
1. DriftSID-Bench GitHub README.md & croissant.json
2. Hugging Face dataset card (rishabhmisra/driftsid-bench YAML tags: arxiv:XXXX.XXXXX)
3. rishabhmisra.github.io (_data/datasets.yml)
4. whoami (data/publications_datasets.yaml + rebuilt dist/* bundles)

Usage:
  python3 scripts/attach_arxiv_id.py 2701.12345
"""

import json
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
    arxiv_doi = f"10.48550/arXiv.{arxiv_id}"
    root = Path("/Users/rishabhmisra/Documents/website")

    # 1. DriftSID-Bench README.md & croissant.json
    ds_readme = root / "DriftSID-Bench" / "README.md"
    if ds_readme.exists():
        txt = ds_readme.read_text(encoding="utf-8")
        if f"arxiv.org/abs/{arxiv_id}" not in txt:
            badge = f"[![arXiv](https://img.shields.io/badge/arXiv-{arxiv_id}-b31b1b.svg)]({arxiv_url})\n"
            txt = badge + txt
            ds_readme.write_text(txt, encoding="utf-8")
            print(f"[1/4] Stamped {ds_readme}")

    for croissant_path in [
        root / "DriftSID-Bench" / "croissant.json",
        root / "rishabhmisra.github.io" / "images" / "datasets" / "driftsid-bench" / "croissant.json",
    ]:
        if croissant_path.exists():
            cdata = json.loads(croissant_path.read_text(encoding="utf-8"))
            cdata["citeAs"] = (
                f"@article{{misra2026driftsidbench, title={{DriftSID-Bench: Measuring Semantic-ID Codebook Drift, "
                f"Head-vs-Cold Trade-Offs, and Serving Physics in Generative Recommendation}}, "
                f"author={{Misra, Rishabh}}, journal={{arXiv preprint arXiv:{arxiv_id}}}, year={{2026}}, "
                f"url={{{arxiv_url}}}}}"
            )
            croissant_path.write_text(json.dumps(cdata, indent=2) + "\n", encoding="utf-8")
            print(f"[1/4] Updated citeAs in {croissant_path}")

    # 2. Hugging Face dataset card YAML tag (triggers official HF Papers <-> Dataset auto-linking)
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
            print(f"[2/4] Uploaded arxiv:{arxiv_id} tag to huggingface.co/datasets/rishabhmisra/driftsid-bench")

    # 3. rishabhmisra.github.io/_data/datasets.yml
    web_ds = root / "rishabhmisra.github.io" / "_data" / "datasets.yml"
    if web_ds.exists():
        wtxt = web_ds.read_text(encoding="utf-8")
        wtxt = wtxt.replace(
            '    paper_url: "/DriftSID_Bench.pdf"\n    paper_label: "Specification Paper (PDF) ↗"',
            f'    paper_url: "{arxiv_url}"\n    paper_label: "arXiv Paper ({arxiv_id}) ↗"',
            1,
        )
        wtxt = wtxt.replace(
            '    identifier: "github:rishabhmisra/DriftSID-Bench"',
            f'    identifier: "arXiv:{arxiv_id}"',
            1,
        )
        wtxt = wtxt.replace(
            "        year={2026},\n        url={https://rishabhmisra.github.io/datasets/driftsid-bench/}",
            f"        journal={{arXiv preprint arXiv:{arxiv_id}}},\n        year={{2026}},\n        url={{{arxiv_url}}}",
            1,
        )
        web_ds.write_text(wtxt, encoding="utf-8")
        print(f"[3/4] Updated {web_ds}")

    # 4. whoami/data/publications_datasets.yaml + dist/* rebuild
    whoami_ds = root / "whoami" / "data" / "publications_datasets.yaml"
    if whoami_ds.exists():
        utxt = whoami_ds.read_text(encoding="utf-8")
        utxt = utxt.replace(
            '    venue: "DriftSID-Bench Technical Specification"\n    year: 2026\n    url: "https://rishabhmisra.github.io/datasets/driftsid-bench/"',
            f'    venue: "arXiv:{arxiv_id}"\n    year: 2026\n    doi: "{arxiv_doi}"\n    url: "{arxiv_url}"',
            1,
        )
        if f'citation_url: "{arxiv_url}"' not in utxt:
            utxt = utxt.replace(
                '    doc_pdf_url: "https://rishabhmisra.github.io/DriftSID_Bench.pdf"\n',
                f'    doc_pdf_url: "https://rishabhmisra.github.io/DriftSID_Bench.pdf"\n    citation_url: "{arxiv_url}"\n    doi: "{arxiv_doi}"\n',
                1,
            )
        whoami_ds.write_text(utxt, encoding="utf-8")
        subprocess.run(
            [
                "uv",
                "run",
                "--with",
                "jsonschema",
                "--with",
                "pyyaml",
                "python3",
                str(root / "whoami" / "scripts" / "build_bundles.py"),
            ],
            cwd=str(root / "whoami"),
            check=True,
        )
        print(f"[4/4] Updated {whoami_ds} and rebuilt whoami/dist/*")

    print(f"All 4 targets stamped with arXiv:{arxiv_id}!")


if __name__ == "__main__":
    main()
