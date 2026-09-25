"""
brfss2023_subset.py
Subset the CDC BRFSS 2023 (LLCP2023) SAS transport file to the variables
needed for the Medicaid expansion x CVD capstone analysis.

Usage:
    python brfss2023_subset.py LLCP2023XPT.zip
    python brfss2023_subset.py LLCP2023.XPT --out brfss2023_subset.parquet
"""
import argparse
import glob
import os
import sys
import zipfile

import numpy as np
import pandas as pd

KEEP = [
    "_STATE", "_LLCPWT", "_STSTR", "_PSU",           # geography + survey design
    "CVDINFR4", "CVDCRHD4", "CVDSTRK3", "_MICHD",    # CVD outcomes
    "CHECKUP1", "CHOLCHK3", "_CHOLCH3",              # preventive care
    "PERSDOC3", "MEDCOST1",                          # access to care
    "_INCOMG1", "_RACEGR3", "_AGEG5YR", "_AGE80", "SEXVAR",  # subgroups
    "DIABETE4", "_SMOKER3", "_BMI5CAT",              # clinical covariates
    "PRIMINS1", "_HLTHPL1",                          # insurance
]
TERRITORIES = [66, 72, 78]          # Guam, Puerto Rico, US Virgin Islands
DESIGN = {"_LLCPWT", "_STSTR", "_PSU"}


def locate_xpt(path):
    """Return path to the .XPT file, extracting it from a ZIP if needed."""
    if path.lower().endswith(".zip"):
        with zipfile.ZipFile(path) as z:
            members = [m for m in z.namelist() if ".xpt" in m.lower()]
            if not members:
                sys.exit(f"No .XPT file found inside {path}")
            print(f"Extracting {members[0]!r} ...")
            z.extract(members[0], os.path.dirname(os.path.abspath(path)))
            extracted = os.path.join(os.path.dirname(os.path.abspath(path)), members[0])
        # CDC files sometimes have a trailing space in the name; normalise it
        clean = extracted.strip()
        if clean != extracted:
            os.replace(extracted, clean)
        return clean
    if os.path.exists(path):
        return path
    hits = glob.glob(path + "*")  # handles trailing-space filenames
    if hits:
        return hits[0]
    sys.exit(f"File not found: {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input", help="LLCP2023XPT.zip or LLCP2023.XPT")
    ap.add_argument("--out", default="brfss2023_subset.parquet")
    ap.add_argument("--chunksize", type=int, default=50_000)
    args = ap.parse_args()

    xpt = locate_xpt(args.input)
    print(f"Reading {xpt} in chunks of {args.chunksize:,} rows ...")

    reader = pd.read_sas(xpt, format="xport", encoding="latin1",
                         chunksize=args.chunksize)
    parts, total = [], 0
    for i, chunk in enumerate(reader):
        if i == 0:
            missing = set(KEEP) - set(chunk.columns)
            if missing:
                sys.exit(f"Variables not in file (check codebook): {sorted(missing)}")
        total += len(chunk)
        chunk = chunk[KEEP]
        parts.append(chunk[~chunk["_STATE"].isin(TERRITORIES)])
        print(f"  chunk {i + 1}: {total:,} rows read", end="\r")
    reader.close()
    print()

    df = pd.concat(parts, ignore_index=True)

    # SAS transport stores some zeros as tiny floats (e.g. 5.4e-79); fix them
    for c in df.columns:
        if c not in DESIGN:
            df.loc[df[c].abs() < 1e-10, c] = 0

    # Store coded variables as small nullable integers (smaller file)
    for c in df.columns:
        if c not in DESIGN and c != "_AGE80":
            df[c] = df[c].round().astype("Int16")
    df["_STSTR"] = df["_STSTR"].round().astype("Int64")

    # Sanity checks
    n_states = df["_STATE"].nunique()
    michd = df["_MICHD"].isin([1, 2])
    wt_prev = np.average(df.loc[michd, "_MICHD"].eq(1),
                         weights=df.loc[michd, "_LLCPWT"]) * 100
    print(f"Rows read:            {total:,}")
    print(f"Rows kept (states+DC): {len(df):,}")
    print(f"Jurisdictions:        {n_states} (expect 49: KY and PA are not in the 2023 file)")
    print(f"Weighted MI/CHD prev: {wt_prev:.2f}% (codebook: 6.47% incl. territories)")

    try:
        df.to_parquet(args.out, index=False)
        out = args.out
    except ImportError:
        out = os.path.splitext(args.out)[0] + ".csv"
        print("pyarrow not installed; writing CSV instead.")
        df.to_csv(out, index=False)
    print(f"Saved {out} ({os.path.getsize(out) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
