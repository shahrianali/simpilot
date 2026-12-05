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
python manage.py check
python manage.py makemigrations --check --dry-run
python manage.py test workbench -v 2
