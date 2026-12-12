#!/usr/bin/env bash
set -euo pipefail
pgbin=/usr/lib/postgresql/16/bin
for tool in python3 gnuplot "$pgbin/initdb"; do
    command -v "$tool" >/dev/null || { echo "Missing $tool. See README.md for Ubuntu prerequisites." >&2; exit 1; }
done
if [[ ! -x .venv/bin/python ]]; then python3 -m venv .venv; fi
if [[ ! -f .venv/.workbench-ready || requirements-workbench.lock -nt .venv/.workbench-ready || requirements.lock -nt .venv/.workbench-ready ]]; then
    .venv/bin/python -m pip install -r requirements-workbench.lock
    touch .venv/.workbench-ready
fi
local_dir=${SIMPILOT_LOCAL_DIR:-"$PWD/.m5"}
mkdir -p "$local_dir"
local_dir=$(realpath "$local_dir")
export SIMPILOT_STORE=${SIMPILOT_STORE:-"$local_dir/store"}
export PGHOST="$local_dir/socket" PGPORT=55439 PGDATABASE=simpilot PGUSER="$(id -un)"
install -d -m 700 "$local_dir" "$PGHOST"
if [[ ! -f "$local_dir/pgdata/PG_VERSION" ]]; then
    "$pgbin/initdb" -D "$local_dir/pgdata" --auth-local=trust --auth-host=reject >/dev/null
fi
if ! "$pgbin/pg_ctl" -D "$local_dir/pgdata" status >/dev/null; then
    "$pgbin/pg_ctl" -D "$local_dir/pgdata" -l "$local_dir/postgres.log" -o "-k '$PGHOST' -p $PGPORT -c listen_addresses=''" -w start
fi
if [[ "$(psql -d postgres -Atc "SELECT 1 FROM pg_database WHERE datname='simpilot'")" != 1 ]]; then createdb simpilot; fi
.venv/bin/python manage.py migrate --noinput
port=${PORT:-8765}
.venv/bin/python manage.py runserver "127.0.0.1:$port" --noreload &
web=$!
.venv/bin/python manage.py run_next --watch &
worker=$!
trap 'kill "$web" "$worker" 2>/dev/null || true; wait || true' EXIT
trap 'exit 130' INT TERM
echo "SimPilot: http://127.0.0.1:$port/ (Ctrl+C to stop the web app and worker)"
wait -n "$web" "$worker"
