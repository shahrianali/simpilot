"""M19 CPU benchmark for streaming high-fidelity heat responses (Linux/WSL)."""
import argparse
import hashlib
import json
from pathlib import Path
import resource
import time

import numpy as np

from .multifidelity import END_TIME, SETTINGS


def plan(designs, workspace_bytes):
    nodes, steps = SETTINGS["high"]
    # Allow eight float64 grid arrays per row for state, stencil and temporaries.
    allowance = 8 * nodes * 8
    batch = min(designs, workspace_bytes // allowance)
    if designs < 1 or batch < 1:
        raise ValueError("need a positive design count and workspace for at least one row")
    return dict(batch=batch, batches=(designs + batch - 1) // batch,
                planned_array_bytes=batch * allowance, updates=designs*nodes*steps)


def benchmark(designs, workspace_bytes):
    schedule = plan(designs, workspace_bytes)
    nodes, steps = SETTINGS["high"]
    batch = schedule["batch"]
    digest = hashlib.sha256()
    x = np.arange(nodes) / nodes
    initial = np.cos(2*np.pi*x) + 0.5*np.cos(6*np.pi*x)
    start = time.perf_counter()
    for first in range(0, designs, batch):
        ids = np.arange(first, min(first + batch, designs))
        k = 0.02 + 0.18 * (ids + 0.5) / designs
        ratio = (k * END_TIME * nodes**2 / steps)[:, None]
        u = np.tile(initial, (len(ids), 1))
        for _ in range(steps):
            u += ratio * (np.roll(u, 1, axis=1) - 2*u + np.roll(u, -1, axis=1))
        digest.update(u[:, 0].astype("<f8").tobytes())
    return dict(**schedule, seconds=time.perf_counter()-start,
                process_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                sha256=digest.hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--designs", type=int, required=True)
    parser.add_argument("--workspace-bytes", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream:
        record = dict(designs=args.designs, workspace_bytes=args.workspace_bytes)
        try:
            if args.plan_only:
                record.update(plan(args.designs, args.workspace_bytes), status="planned")
            else:
                record.update(benchmark(args.designs, args.workspace_bytes), status="complete")
        except (ValueError, MemoryError) as error:
            record.update(status="failed", error=str(error))
            json.dump(record, stream)
            raise SystemExit(1)
        json.dump(record, stream)
