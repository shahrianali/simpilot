"""Convert Yeh's UCI dataset 165 to a grouped SimPilot CSV using only the standard library."""
import argparse
import csv
import hashlib
import io
from decimal import Decimal
from pathlib import Path
from urllib.request import urlopen


URL = "https://archive.ics.uci.edu/static/public/165/data.csv"
SOURCE_SHA256 = "8d4b15b6fc68cd932d745cbd663d5ceae66dd54422e99c1e4865f2936ab7e2af"
COMPONENTS = ["Cement", "Blast Furnace Slag", "Fly Ash", "Water", "Superplasticizer",
              "Coarse Aggregate", "Fine Aggregate"]
COLUMNS = COMPONENTS + ["Age", "Concrete compressive strength"]


def prepare(raw, output):
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA256:
        raise ValueError("UCI source differs from the verified release")
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8"), newline=""))
    if reader.fieldnames != COLUMNS:
        raise ValueError("unexpected UCI columns")
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=[*COLUMNS, "mixture_id"], lineterminator="\n")
    writer.writeheader()
    groups = set()
    for row in reader:
        # Age and measured strength cannot identify a mixture formulation.
        mixture = "|".join(format(Decimal(row[name]).normalize(), "f") for name in COMPONENTS)
        key = hashlib.sha256(mixture.encode("ascii")).hexdigest()
        groups.add(key)
        writer.writerow(dict(row, mixture_id=key))
    body = buf.getvalue().encode("utf-8")
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        if output.read_bytes() != body:
            raise ValueError(f"refusing to overwrite a different file at {output}")
    else:
        with output.open("xb") as stream:
            stream.write(body)
    print(f"{output}: {len(groups)} mixtures, SHA-256 {hashlib.sha256(body).hexdigest()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="local original UCI CSV; default downloads the pinned source")
    parser.add_argument("--out", type=Path, default=Path("artifacts/m7-source/concrete-grouped.csv"))
    args = parser.parse_args()
    if args.source:
        raw = args.source.read_bytes()
    else:
        with urlopen(URL, timeout=30) as response:
            raw = response.read()
    prepare(raw, args.out)
