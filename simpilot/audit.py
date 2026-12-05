"""Shared PostgreSQL inspection ledger and repeatable read-only SQLite import."""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import sqlite3

import psycopg

from .data import digest


def connect(settings=None):
    if settings is None:
        settings = {key: os.environ.get(env, default) for key, env, default in (
            ("NAME", "PGDATABASE", "simpilot"), ("HOST", "PGHOST", "127.0.0.1"),
            ("PORT", "PGPORT", "55432"), ("USER", "PGUSER", "simpilot"),
            ("PASSWORD", "PGPASSWORD", ""))}
    return psycopg.connect(dbname=settings["NAME"], host=settings["HOST"], port=settings["PORT"],
                           user=settings["USER"], password=settings["PASSWORD"], connect_timeout=5)


def history(db, dataset):
    return db.execute("SELECT split,spec,time FROM simpilot_inspections WHERE dataset=%s "
                      "ORDER BY time::timestamptz,id", (dataset,)).fetchall()


def local_path(settings):
    value = os.environ.get("SIMPILOT_LOCAL_LEDGER")
    return Path(value) if value and settings is None else None


def local_connection(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE IF NOT EXISTS inspections (dataset TEXT, split TEXT, spec TEXT,"
               " histories TEXT, attempt TEXT, time TEXT)")
    return db


def prior_inspections(dataset, settings=None):
    path = local_path(settings)
    if path:
        db = local_connection(path)
        try:
            return db.execute("SELECT split,spec,time FROM inspections WHERE dataset=? ORDER BY rowid",
                              (dataset,)).fetchall()
        finally:
            db.close()
    with connect(settings) as db:
        return history(db, dataset)


def record_inspection(manifest, spec_hash, history_hash, out, settings=None):
    dataset, split = manifest["dataset_version"], manifest["split_sha256"]
    path = local_path(settings)
    if path:
        db = local_connection(path)
        try:
            db.execute("BEGIN IMMEDIATE")
            prior = db.execute("SELECT split,spec,time FROM inspections WHERE dataset=? ORDER BY rowid",
                               (dataset,)).fetchall()
            when = datetime.now(timezone.utc).isoformat()
            row = (dataset, split, spec_hash, history_hash, str(out.resolve()), when)
            db.execute("INSERT INTO inspections VALUES (?,?,?,?,?,?)", row)
            db.commit()
        finally:
            db.close()
    else:
        with connect(settings) as db:
            db.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s,0))", (dataset,))
            prior = history(db, dataset)
            when = datetime.now(timezone.utc).isoformat()
            db.execute("INSERT INTO simpilot_inspections(dataset,split,spec,histories,attempt,time) "
                       "VALUES (%s,%s,%s,%s,%s,%s)", (dataset, split, spec_hash, history_hash,
                                                      str(out.resolve()), when))
    return dict(dataset=dataset,split=split,spec=spec_hash,histories=history_hash,
                inspected_at=when,prior_inspections=prior,
                audit_scope="local" if path else "shared",
                event_id=digest((dataset, split, spec_hash, history_hash, str(out.resolve()), when)),
                exploratory=any(s != split or spec != spec_hash for s,spec,_ in prior))


def import_legacy(path):
    source = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        rows = source.execute("SELECT dataset,split,spec,histories,attempt,time FROM inspections "
                              "ORDER BY rowid").fetchall()
    finally:
        source.close()
    with connect() as db:
        db.execute("LOCK TABLE simpilot_inspections IN SHARE ROW EXCLUSIVE MODE")
        added = 0
        occurrences = {}
        for row in rows:
            index = occurrences.get(row, 0)
            occurrences[row] = index + 1
            key = digest(row) if index == 0 else digest([row, index])
            added += db.execute("INSERT INTO simpilot_inspections(dataset,split,spec,histories,"
                                "attempt,time,legacy_key) VALUES (%s,%s,%s,%s,%s,%s,%s) "
                                "ON CONFLICT (legacy_key) DO NOTHING", (*row, key)).rowcount
    return added


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--import-sqlite", required=True, type=Path)
    print("Imported inspections:", import_legacy(parser.parse_args().import_sqlite))
