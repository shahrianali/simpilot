#!/usr/bin/env bash
set -euo pipefail

# Restrict trust authentication to an owner-only temporary Unix socket.
pgbin=/usr/lib/postgresql/16/bin
cluster=$(mktemp -d /tmp/simpilot-pg.XXXXXXXX)
cleanup() {
  if [[ -f "$cluster/data/postmaster.pid" ]]; then
    "$pgbin/pg_ctl" -D "$cluster/data" -m fast -w stop
  fi
  rm -rf -- "$cluster"
}
trap cleanup EXIT
export PGHOST="$cluster" PGPORT=55439 PGUSER="$(id -un)" PGDATABASE=simpilot
"$pgbin/initdb" -D "$cluster/data" --no-locale --encoding=UTF8 --auth-local=trust --auth-host=reject >/dev/null
"$pgbin/pg_ctl" -D "$cluster/data" -l "$cluster/server.log" -o "-c listen_addresses= -k $cluster -p $PGPORT" -w start
"$pgbin/createdb" simpilot
python manage.py migrate --noinput
if [[ "${1:-}" == engine ]]; then
  bash scripts/ci-engine.sh
  exit
fi
# An explicitly offline final records its event locally, then imports exactly once.
SIMPILOT_LOCAL_LEDGER="$cluster/offline.sqlite" python -m simpilot run --mode final --config examples/runner-smoke.json --out "$cluster/offline"
python - "$cluster" <<'PY'
import sys
from pathlib import Path

from simpilot.audit import connect, import_legacy, prior_inspections
from simpilot.reporting import read

root = Path(sys.argv[1])
event = read(root / "offline/inspection.json")
assert event["audit_scope"] == "local"
assert read(root / "offline/manifest.json")["audit_scope"] == "local"
assert not prior_inspections(event["dataset"])
assert import_legacy(root / "offline.sqlite") == 1
assert import_legacy(root / "offline.sqlite") == 0
with connect() as db:
    assert db.execute("SELECT legacy_key FROM simpilot_inspections").fetchone()[0] == event["event_id"]
assert len(prior_inspections(event["dataset"])) == 1
PY
python manage.py check
python manage.py makemigrations --check --dry-run
python manage.py test workbench -v 2
