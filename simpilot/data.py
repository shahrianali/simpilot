import csv
import hashlib
import io
import json
import math
from collections import Counter
from pathlib import Path

from sklearn.datasets import make_classification, make_friedman1


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def source(cfg):
    if cfg["source"] == "csv":
        with Path(cfg["path"]).open("rb") as stream:
            return stream.read(10 * 1024**2 + 1)
    if cfg["source"] not in ("synthetic_friedman1", "synthetic_classification_v1"):
        raise ValueError("unsupported source")
    n, k = cfg["n_samples"], cfg["n_features"]
    if not 200 <= n <= 10000 or not 5 <= k <= 50:
        raise ValueError("demo requires 200-10000 rows and 5-50 features")
    if cfg["source"] == "synthetic_classification_v1":
        x, y = make_classification(n_samples=n, n_features=k, n_informative=4, n_redundant=1,
                                   n_classes=3, weights=[0.7, 0.2, 0.1], n_clusters_per_class=1,
                                   flip_y=0.01, random_state=cfg["generation_seed"])
        y = [f"class_{i}" for i in y]
    else:
        x, y = make_friedman1(n_samples=n, n_features=k, noise=cfg["noise"],
                              random_state=cfg["generation_seed"])
    buf = io.StringIO(newline="")
    writer = csv.writer(buf)
    writer.writerow([f"x{i+1}" for i in range(k)] + ["target"])
    writer.writerows([*features, target] for features, target in zip(x, y))
    return buf.getvalue().encode()


def ingest(cfg, roles, contract=None, *, class_order=None):
    raw = source(cfg)
    if len(raw) > 10 * 1024**2:
        raise ValueError("CSV exceeds 10 MiB")
    sha = hashlib.sha256(raw).hexdigest()
    if cfg.get("expected_sha256") not in (None, sha):
        raise ValueError("source SHA-256 mismatch")
    parser = {"encoding": "utf-8", "delimiter": ",", "headers": "strip", "version": 1}
    if any(cfg.get(k, parser[k]) != parser[k] for k in ("encoding", "delimiter")):
        raise ValueError("expected UTF-8 comma-delimited CSV")
    mixed = contract is not None and contract["schema_version"] == 2
    if mixed:
        parser.update(version=2, feature_types={name: spec["type"] for name, spec in contract["features"].items()},
                      missing_values=contract["missing_values"])
    if class_order is not None:
        parser["class_order"] = list(class_order)
    version = digest([sha, parser])
    reader = csv.reader(io.StringIO(raw.decode(), newline=""), strict=True)
    original = next(reader, [])
    names = [name.strip() for name in original]
    if not names or "" in names or len(set(names)) != len(names):
        raise ValueError("headers must be nonempty and unique after trimming")
    features, target = roles["features"], roles["target"]
    ident, group = roles.get("id"), roles.get("group")
    assigned = features + roles.get("declared_outputs", []) + roles.get("ignored", [])
    assigned += [target] + [v for v in (ident, group) if v is not None]
    if not 1 <= len(features) <= 50 or Counter(assigned) != Counter(names):
        raise ValueError(f"assign each header exactly once and select 1-50 features: {names}")
    rows, fingerprints, groups, exact = {}, {}, {}, set()
    for pos, values in enumerate(reader, 1):
        if len(values) != len(names):
            raise ValueError(f"record {pos}: expected {len(names)} fields, got {len(values)}")
        record = dict(zip(names, values))
        rid = record[ident].strip() if ident else f"{version}-{pos}"
        if not rid or rid in rows:
            raise ValueError(f"record {pos}: empty or duplicate ID {rid!r}")
        parsed = []
        for name in [*features, target]:
            value = record[name].strip()
            if name == target and class_order is not None:
                if value not in class_order:
                    raise ValueError(f"record {pos}, column {name}: label outside declared vocabulary")
                parsed.append(value)
                continue
            if mixed and name != target:
                if not value and contract["missing_values"] == "impute":
                    parsed.append(None)
                    continue
                if parser["feature_types"][name] == "categorical":
                    if not value:
                        raise ValueError(f"record {pos}, column {name}: missing category")
                    parsed.append(value)
                    continue
            try:
                number = float(value)
                if not math.isfinite(number):
                    raise ValueError
            except ValueError:
                raise ValueError(f"record {pos}, column {name}: expected finite number") from None
            parsed.append(number or 0.0)
        x, y = parsed[:-1], parsed[-1]
        fp = digest(x)
        key = record[group].strip() if group else fp
        if not key or fingerprints.setdefault(fp, key) != key:
            raise ValueError(f"record {pos}: missing or conflicting group {key!r}, previous {fingerprints.get(fp)!r}")
        rows[rid] = (x, y)
        groups[rid] = key
        exact.add(tuple(values))
        if pos > 10000:
            raise ValueError("maximum 10000 rows")
    if len(rows) < 200:
        raise ValueError("minimum 200 rows")
    manifest = dict(dataset_version=version, source_sha256=sha, parser=parser,
                    parser_sha256=digest(parser), headers=dict(zip(original, names)),
                    rows=len(rows), columns=len(names), roles=roles, source=cfg,
                    repeated_rows=len(rows)-len(exact), repeated_inputs=len(rows)-len(fingerprints))
    return rows, groups, manifest
