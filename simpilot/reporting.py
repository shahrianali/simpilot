"""Export paired checkpoint tables and render curves directly from the exported summary."""
import csv
import hashlib
import json
import math
import statistics
import subprocess
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from .policies import resolve_policies, resolve_reference


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def table(path, header, rows):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def render(out, split, summary, titles):
    source = f"{split}_summary.csv"
    # Columns: labels followed by (mean, sample SD) for each metric and policy.
    clauses = []
    colors = ("#23689b", "#bd562d", "#41814e", "#8d58a5", "#a37b0c", "#438b8e")
    with TemporaryDirectory(dir=out) as tmp:
        for i, metric in enumerate(("MAE", "RMSE")):
            series = []
            for j, title in enumerate(titles):
                color = colors[j % len(colors)]
                col = 2 + 2 * (i * len(titles) + j)
                curve = f'"{source}" using 1:{col}:{col+1} with yerrorbars'
                series.append(f'"{source}" using 1:{col} with lines lw 2 lc rgb "{color}" notitle')
                series.append(f'{curve} lw 2 pt {7+2*j} lc rgb "{color}" title "{title}" noenhanced')
                # gnuplot table mode exports the actual plotted coordinates and error bars.
                dest = f"{Path(tmp).name}/curve"
                command = f'set table "{dest}"\nplot {curve}\nunset table\n'
                subprocess.run(["gnuplot"], cwd=out, check=True, text=True,
                               input='set datafile separator ","\nset format "%.17g"\n'+command)
                lines = [s.split() for s in (out/dest).read_text().splitlines()
                         if s.strip() and not s.startswith("#")]
                for fields, row in zip(lines, summary, strict=True):
                    y, sd = row[col-1:col+1]
                    for actual, expected in zip(fields[:4], (row[0], y, y-sd, y+sd), strict=True):
                        if not math.isclose(float(actual), expected, rel_tol=1e-8, abs_tol=1e-10):
                            raise ValueError(f"{split} {metric} plotted coordinate mismatch")
            clauses.append(f'set ylabel "{metric} (target units)"\nplot ' + ", ".join(series))
        setup = f"""set terminal pngcairo size 1440,660 font "Sans,13"
set datafile separator ","
set output "{split}_learning_curves.png"
set multiplot layout 1,2 title "{split.title()} | Random forest error by acquisition policy"
set key top right
set xlabel "Revealed pool labels"
set grid ytics
set bars small
"""
        subprocess.run(["gnuplot"], cwd=out, text=True, check=True,
                       input=setup+"\n".join(clauses)+"\nunset multiplot\n")


def export_report(bundle, out):
    manifest = read(bundle/"manifest.json")
    cfg = manifest["config"]
    traces = read(bundle/"trajectories.json")
    parts = read(bundle/"split.json")
    metrics, predictions, timings, events = [], [], [], []
    cfg_budget = cfg["budget"]
    budgets = [*range(cfg_budget["initial"], cfg_budget["total"], cfg_budget["batch"]), cfg_budget["total"]]
    variants = resolve_policies(cfg)
    policies = [variant["id"] for variant in variants]
    legacy = "policies" not in cfg
    titles = ["Uniform random", "Forest disagreement"] if legacy else policies
    reference = resolve_reference(cfg, variants)
    expected = {(s,p) for s in cfg["paired_seeds"] for p in policies}
    groups = defaultdict(dict)
    splits = ["validation", "test"] if manifest["test_status"] == "inspected" else ["validation"]
    for trace in traces:
        seed, policy = trace["paired_seed"], trace["policy"]
        if (seed, policy) not in expected:
            raise ValueError("unexpected trajectory")
        expected.remove((seed, policy))
        events.extend(dict(paired_seed=seed, policy=policy, **e) for e in trace["history"])
        for n, point in zip(budgets, trace["checkpoints"], strict=True):
            if point["label_count"] != n:
                raise ValueError("checkpoint budget mismatch")
            timings.append((seed,policy,n,*[point[k+"_seconds"] for k in ("fit","selection","evaluation")],
                            point.get("test_evaluation_seconds")))
            for split in splits:
                pred = point["predictions" if split=="validation" else "test_predictions"]
                if [r["row_id"] for r in pred] != parts[split]:
                    raise ValueError("evaluation row mismatch")
                for model in ("mean","forest"):
                    errors = [r[model]-r["actual"] for r in pred]
                    computed = statistics.fmean(map(abs,errors)), math.sqrt(statistics.fmean(e*e for e in errors))
                    for metric, calculated in zip(("mae","rmse"), computed):
                        value = point[split][model][metric]
                        if not math.isclose(value, calculated, abs_tol=1e-12, rel_tol=1e-12):
                            raise ValueError(f"{split} {metric} mismatch with saved predictions")
                        metrics.append((seed,policy,n,split,model,metric,value,cfg.get("units","unknown")))
                        if model == "forest":
                            groups[split,n,metric,policy][seed] = value
                    predictions.extend((seed,policy,n,split,model,r["row_id"],r["actual"],r[model]) for r in pred)
    if expected:
        raise ValueError("missing trajectories")
    table(out/"metrics.csv", ["seed","policy","labels","split","model","metric","value","units"], metrics)
    table(out/"predictions.csv", ["seed","policy","labels","split","model","row_id","actual","prediction"], predictions)
    table(out/"timings.csv", ["seed","policy","labels","fit_s","selection_s","validation_s","test_s"], timings)
    (out/"acquisitions.jsonl").write_text("".join(json.dumps(e)+"\n" for e in events))
    subject = "Both policies" if legacy else "All policy variants"
    bars = "Error bars show one sample standard deviation over repetitions on this split."
    if legacy:
        bars += " Positive paired MAE differences favor disagreement."
    lines = ["# Paired acquisition report", "",
             f"Source: {cfg['dataset']['source']}. Fixed split, seeds {cfg['paired_seeds']}.",
             f"Question: which policy gives lower forest error at matched label counts? Target units: {cfg.get('units','unknown')}.",
             f"{subject} use identical initial IDs and learner seeds within each repetition.", bars,
             "The full per-seed metrics for both predictors are in metrics.csv. This offline replay measures prediction error; it does not measure real acquisition costs."]
    if not legacy:
        rows = ["| Variant ID | Display label | Strategy | Version | Parameters |",
                "| --- | --- | --- | --- | --- |"]
        for variant in variants:
            # Numeric character references keep user text inert inside a Markdown table.
            label = "".join(c if c.isalnum() or c == " " else f"&#{ord(c)};"
                            for c in variant["label"])
            params = json.dumps(variant["parameters"], sort_keys=True)
            rows.append(f'| `{variant["id"]}` | {label} | `{variant["strategy"]}` | {variant["version"]} | `{params}` |')
        lines.append("\n".join(rows))
    contrasts = []
    for split in splits:
        summary = []
        for n in budgets:
            row = [n]
            for metric in ("mae","rmse"):
                for policy in policies:
                    values = groups[split,n,metric,policy].values()
                    row.extend([statistics.mean(values), statistics.stdev(values) if len(values)>1 else 0])
                    if not legacy and policy != reference:
                        anchor = groups[split,n,metric,reference]
                        candidate = groups[split,n,metric,policy]
                        diffs = [anchor[s] - candidate[s] for s in cfg["paired_seeds"]]
                        contrasts.append((split,n,metric,reference,policy,len(diffs),
                                          statistics.mean(diffs),statistics.stdev(diffs) if len(diffs) > 1 else 0))
            summary.append(row)
        header = ["labels"]+[f"{p}_{m}_{stat}" for m in ("mae","rmse") for p in policies for stat in ("mean","sd")]
        table(out/f"{split}_summary.csv",header,summary)
        render(out,split,summary,titles)
        last = summary[-1]
        lines.extend(["", f"## {split.title()}"])
        if legacy:
            lines.extend([f"At {last[0]} labels, mean MAE was {last[1]:.6f} for random and {last[3]:.6f} for disagreement.",
                          f"Mean paired difference (random minus disagreement): {last[1]-last[3]:+.6f}."])
        else:
            lines.append(f"Mean forest MAE at {last[0]} labels")
            lines.append("\n".join(f"- `{policy}`  {last[1+2*j]:.6f}" for j,policy in enumerate(policies)))
        lines.append(f"![{split} learning curves]({split}_learning_curves.png)")
    if contrasts:
        table(out/"paired_differences.csv", ["split","labels","metric","reference_policy","policy",
                                             "paired_seeds","mean_difference","sd_difference"], contrasts)
        lines.append(f"The [paired differences](paired_differences.csv) subtract each variant's forest error "
                     f"from the reference `{reference}` error within each seed. Positive differences favor the variant.")
    if manifest.get("exploratory"):
        lines.append("Exploratory: this dataset was previously inspected under a different protocol.")
    lines.extend(["", "Source revision unavailable in this unversioned workspace. Numeric reproduction uses the recorded environment.",
                  "A repeat evaluation of the same test population is reproduction, not independent evidence."])
    (out/"report.md").write_text("\n\n".join(lines)+"\n")


def inventory(out, mode):
    files = {f.name: dict(bytes=f.stat().st_size, sha256=checksum(f)) for f in sorted(out.iterdir())
             if f.is_file() and f.name != "artifact_manifest.json"}
    save(out/"artifact_manifest.json", dict(status="complete", mode=mode, files=files))
