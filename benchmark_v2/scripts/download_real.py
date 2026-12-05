#!/usr/bin/env python
"""Download real tilt series + alignments from the CryoET Data Portal.

  # 1) find a dataset (searches titles/descriptions)
  python scripts/download_real.py --list --query HIV
  python scripts/download_real.py --list --query Chlamydomonas

  # 2) download N runs (tilt series MRC + IMOD .xf/.tlt alignment)
  python scripts/download_real.py --dataset-id <ID> --n-runs 4

Requires:  pip install cryoet-data-portal "cryoet-alignment>=0.0.10" s3fs
Files go to data/real/raw/<run_name>/.  Then set portal.dataset_id in
configs/real.yaml and run scripts/run_real.py.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def list_datasets(query):
    """List datasets; --query filters (case-insensitive) on title, description,
    organism, cell and sample type. Filtering is done locally because
    server-side string filters are not applied consistently across versions."""
    import cryoet_data_portal as cdp
    client = cdp.Client()
    q = (query or "").lower()
    rows = []
    for d in cdp.Dataset.find(client):
        text = " ".join(str(getattr(d, k, "") or "") for k in
                        ("title", "description", "organism_name", "cell_name", "sample_type"))
        if q and q not in text.lower():
            continue
        rows.append(d)
    for d in sorted(rows, key=lambda d: d.id):
        print(f"{d.id:>7}  {(d.title or '')[:80]}  | {d.organism_name or ''}")
    print(f"\n{len(rows)} datasets.  Check each on "
          "https://cryoetdataportal.czscience.com/datasets/<ID> (tilt series + alignments, +/-60 deg).")


def download(dataset_id, n_runs, out_root):
    import cryoet_data_portal as cdp
    from cryoet_alignment import write
    from cryoet_alignment.io.cryoet_data_portal import Alignment
    client = cdp.Client()
    out_root = Path(out_root)
    done, manifest = set(), []
    for tomo in cdp.Tomogram.find(client, [cdp.Tomogram.run.dataset_id == dataset_id]):
        if len(done) >= n_runs:
            break
        run = tomo.run.name
        if run in done or tomo.alignment is None:
            continue
        ts = tomo.alignment.tiltseries
        if ts is None:
            continue
        d = out_root / run
        d.mkdir(parents=True, exist_ok=True)
        print(f"run {run}: downloading tilt series ({ts.size_x}x{ts.size_y}x{ts.size_z}, "
              f"{ts.pixel_spacing} A/px)")
        ts.download_mrcfile(str(d))
        ali = Alignment.from_s3(tomo.alignment.s3_alignment_metadata, anon=True)
        imod = ali.to_imod(ts_size=(ts.size_x, ts.size_y, ts.size_z), ts_spacing=ts.pixel_spacing)
        write(imod, str(d / run))
        stack = sorted(p for p in d.glob("*.mrc"))
        xf = sorted(d.glob("*.xf"))
        tlt = sorted(d.glob("*.tlt"))
        if not (stack and xf and tlt):
            print(f"  WARNING: missing files in {d} (stack={stack}, xf={xf}, tlt={tlt})")
            continue
        manifest.append({"name": run, "stack": str(stack[0]), "xf": str(xf[0]), "tlt": str(tlt[0]),
                         "pixel_A": float(ts.pixel_spacing), "even": None, "odd": None,
                         "dataset_id": dataset_id, "tomogram_id": tomo.id})
        done.add(run)
    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"\n{len(manifest)} runs written; manifest: {out_root/'manifest.json'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--query", default="")
    ap.add_argument("--dataset-id", type=int)
    ap.add_argument("--n-runs", type=int, default=4)
    ap.add_argument("--out", default="data/real/raw")
    a = ap.parse_args()
    if a.list:
        list_datasets(a.query)
    elif a.dataset_id:
        download(a.dataset_id, a.n_runs, a.out)
    else:
        ap.print_help()
