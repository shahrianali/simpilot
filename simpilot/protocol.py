"""Frozen-history reconstruction, scientific equality, and inspection lineage."""
import json
import math
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

from .data import digest
from .engine import evaluate, fit_checkpoint
from .policies import resolve_policies
from .reporting import read, save


def match(old, new, *, rel=1e-8, absolute=1e-10):
    """Compare scientific output recursively, preserving integer and ID equality."""
    if isinstance(old, dict) and isinstance(new, dict) and old.keys() == new.keys():
        for key in old:
            if key not in {"fit_seconds","evaluation_seconds","selection_seconds","test_evaluation_seconds"}:
                match(old[key], new[key], rel=rel, absolute=absolute)
        return
    if isinstance(old, (list, tuple)) and isinstance(new, (list, tuple)) and len(old)==len(new):
        for a,b in zip(old,new):
            match(a,b, rel=rel, absolute=absolute)
        return
    if isinstance(old,float) and isinstance(new,float):
        if math.isclose(old,new,rel_tol=rel,abs_tol=absolute):
            return
    elif old == new:
        return
    raise ValueError("scientific reproduction mismatch")


def freeze(traces, cfg, parts, out):
    budget = cfg["budget"]
    counts = [*range(budget["initial"],budget["total"],budget["batch"]),budget["total"]]
    pool = set(parts["pool"])
    variants = {v["id"]: v for v in resolve_policies(cfg)}
    expected = {(seed, policy_id) for seed in cfg["paired_seeds"] for policy_id in variants}
    frozen = []
    for trace in traces:
        key = trace["paired_seed"], trace["policy"]
        if key not in expected:
            raise ValueError("unexpected trajectory at freeze")
        expected.remove(key)
        seen = set()
        rounds = []
        for n,event,point in zip(counts,trace["history"],trace["checkpoints"],strict=True):
            ids = event["new_ids"]
            if (list(ids)!=list(event["requested_ids"]) or len(set(ids))!=len(ids)
                    or not set(ids)<=pool-seen):
                raise ValueError("invalid frozen acquisition")
            seen.update(ids)
            if len(seen)!=n or point["label_count"]!=n or event["cumulative_count"]!=n:
                raise ValueError("incomplete checkpoint at freeze")
            step = dict(event=event, forest=point["forest"])
            if "preprocessing" in point:
                step["preprocessing"] = point["preprocessing"]
            rounds.append(step)
        recipe = dict(seed=key[0], policy=key[1], rounds=rounds)
        if "policies" in cfg:
            recipe["policy_variant"] = variants[key[1]]
        if "geometry" in trace:
            recipe["geometry"] = trace["geometry"]
        frozen.append(recipe)
    if expected:
        raise ValueError("missing trajectories at freeze")
    save(out/"frozen_histories.json", frozen)
    return digest(frozen)


def prior_inspections(directory, dataset):
    database = directory/"inspections.sqlite"
    if not database.exists():
        return []
    db = sqlite3.connect(database)
    try:
        return db.execute("SELECT split,spec,time FROM inspections WHERE dataset=? ORDER BY rowid",
                          (dataset,)).fetchall()
    finally:
        db.close()


def record_inspection(directory, manifest, spec_hash, history_hash, out):
    directory.mkdir(parents=True,exist_ok=True)
    db = sqlite3.connect(directory/"inspections.sqlite")
    try:
        db.execute("CREATE TABLE IF NOT EXISTS inspections (dataset TEXT, split TEXT, spec TEXT, histories TEXT, attempt TEXT, time TEXT)")
        db.execute("BEGIN IMMEDIATE")
        lineage = manifest["dataset_version"], manifest["split_sha256"]
        prior = db.execute("SELECT split,spec,time FROM inspections WHERE dataset=? ORDER BY rowid",lineage[:1]).fetchall()
        when = datetime.now(timezone.utc).isoformat()
        db.execute("INSERT INTO inspections VALUES (?,?,?,?,?,?)",
                   (*lineage,spec_hash,history_hash,str(out.resolve()),when))
        db.commit()
        return dict(dataset=lineage[0],split=lineage[1],spec=spec_hash,histories=history_hash,
                    inspected_at=when,prior_inspections=prior,
                    exploratory=any(s!=lineage[1] or spec!=spec_hash for s,spec,_ in prior))
    finally:
        db.close()


def final_evaluation(rows, parts, traces, out, frozen_hash, on_checkpoint=None, types=None):
    frozen = read(out/"frozen_histories.json")
    if digest(frozen)!=frozen_hash:
        raise ValueError("frozen history hash mismatch")
    test = {i:rows[i] for i in parts["test"]}
    for recipe, trace in zip(frozen,traces,strict=True):
        if (recipe["seed"], recipe["policy"]) != (trace["paired_seed"], trace["policy"]):
            raise ValueError("frozen trajectory identity mismatch")
        known = set()
        for step,point in zip(recipe["rounds"],trace["checkpoints"],strict=True):
            known.update(step["event"]["new_ids"])
            start = perf_counter()
            mean, forest, state = fit_checkpoint([rows[i] for i in sorted(known)], step["forest"]["random_state"], types)
            match(step.get("preprocessing"), state)
            if forest.get_params()!=step["forest"]:
                raise ValueError("reconstruction forest settings differ")
            point["test"],point["test_predictions"] = evaluate(mean,forest,test,state)
            point["test_evaluation_seconds"] = perf_counter()-start
            if on_checkpoint:
                on_checkpoint(recipe["seed"],recipe["policy"],point["round_index"],len(known),"test",point["test"])


def development_view(traces):
    return [dict(t, checkpoints=[{k:v for k,v in c.items() if not k.startswith("test")}
                                 for c in t["checkpoints"]]) for t in traces]
