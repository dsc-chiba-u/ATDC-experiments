"""Close a run that was stopped by hand.

A benchmark script writes its metadata file (.json) when it ends.  When a run
is stopped before that, its rows saved so far stay valid but the metadata is
missing.  This script writes it, with the reason and the number of rows, so
that a partial result is never mistaken for a complete one.

usage: finish_partial.py NAME --reason TEXT [--args TEXT]
       (NAME: file name in results/raw without .csv)
"""
import argparse
import datetime

import pandas as pd

from common import RAW, dump_json, env_info

ap = argparse.ArgumentParser()
ap.add_argument("name")
ap.add_argument("--reason", required=True)
ap.add_argument("--args", default="", help="command line of the stopped run")
a = ap.parse_args()
df = pd.read_csv(RAW / f"{a.name}.csv")
meta = {"partial": True, "reason": a.reason, "command": a.args, "rows": len(df),
        "closed": datetime.date.today().isoformat(), "env": env_info()}
for col in ("dataset", "data"):
    if col in df:
        meta["rows_per_" + col] = {str(k): int(v) for k, v in df[col].value_counts(sort=False).items()}
dump_json(meta, RAW / f"{a.name}.json")
print(meta["rows"], "rows;", a.reason)
