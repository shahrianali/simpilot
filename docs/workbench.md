# M5 local database and runner

Run from the project root in Ubuntu with Python 3.12 and gnuplot (pngcairo). The engine-only CLI continues to use requirements.lock. The workbench adds Django and psycopg:

```sh
python3 -m venv .venv   # on a fresh checkout
.venv/bin/python -m pip install -r requirements-workbench.lock
```

## PostgreSQL via Compose

Choose a local database password. For Bash, read it interactively and export it before the first database startup:

```sh
read -rs -p "Local PostgreSQL password: " PGPASSWORD
echo
export PGPASSWORD
docker compose up -d --wait db
.venv/bin/python manage.py migrate
```

Defaults connect to database and user simpilot at 127.0.0.1:55432. PostgreSQL uses a named volume. Stop the service with `docker compose stop db`. For an existing isolated PostgreSQL installation, set PGHOST, PGPORT, PGDATABASE, PGUSER and optionally PGPASSWORD. Django integration tests create and drop a separate test database and require the role to have CREATEDB.

## This workspace's verified native database

The project-local PostgreSQL 16 cluster lives in .m5/pgdata and listens only on a Unix socket under the owner-only .m5 directory. To use it from the project root:

```sh
export PGHOST="$PWD/.m5/socket" PGPORT=55439 PGDATABASE=simpilot PGUSER="$(id -un)"
.venv/bin/python manage.py check
```

The cluster was started for the M5 verification. To stop it, use `/usr/lib/postgresql/16/bin/pg_ctl -D .m5/pgdata stop`. After a stop, restart the last configuration with `/usr/lib/postgresql/16/bin/pg_ctl -D .m5/pgdata -l .m5/postgres.log restart`. Keep the private socket directory and permissions in place.

## Submit and execute one run

```sh
.venv/bin/python manage.py enqueue_run --config examples/runner-smoke.json --mode development --key local-check-1
.venv/bin/python manage.py run_next
.venv/bin/python manage.py shell -c "from workbench.models import RunAttempt; a=RunAttempt.objects.get(run__submission_key='local-check-1'); print(a.pk,a.state,a.metricpoint_set.count(),a.artifact_set.count())"
```

Each run has its own ID and evaluation mode. The local submission key identifies one submission; a different key allows an intentional repeat. Specs are frozen after CSV/synthetic validation and budget/partition checks. A queued CSV is copied to .m5/store/datasets and its byte hash is checked at execution. The smoke config uses an independent synthetic source and development mode. Final mode records a test inspection with the dataset lineage.

The command claims at most one attempt. A PostgreSQL transaction-level advisory lock serializes the short single-runner claim decision. The attempt row lock and owner token protect publication. Computation and hashing occur outside the transaction. Verified staging output is renamed on the same filesystem and its artifact references, metrics and success state commit together. A database rollback after rename can leave an unreferenced directory. Failed attempts retain their evidence. Use the attempt history and recovery controls described in the M6 web workflow below.

Bundles are in .m5/store/attempts/<attempt UUID>. Read report.md and artifact_manifest.json there. Keep .m5/store, the database, and artifacts/evaluation-audit together for durable provenance. For tests:

```sh
.venv/bin/python manage.py test workbench -v 2
.venv/bin/python -m unittest discover -s tests -v
```

## M6 web workflow

Run from the project root using the PostgreSQL settings above. Apply migrations with `.venv/bin/python manage.py migrate`. Start two local processes in separate terminals with the same database environment:

```sh
.venv/bin/python manage.py runserver 127.0.0.1:8765
.venv/bin/python manage.py run_next --watch
```

Open http://127.0.0.1:8765/. Upload a UTF-8 CSV, inspect up to five sample rows, and assign each column a role. Freeze the experiment, review split counts, duplicate counts, seeds and label budget, then queue development or final evaluation. Final evaluation scores test labels after every acquisition history freezes. The comparison, report and ZIP links read published artifacts. Refresh run details to see new checkpoints. Each attempt has its own results URL via the attempt query parameter.

The worker updates its heartbeat every ten seconds and checks cancellation at checkpoint, stage and publication boundaries. A queued attempt cancels immediately. If a heartbeat is over two minutes old, explicitly recover the attempt from its details page to invalidate the worker token, then retry. Retry starts a numbered attempt for the same run, spec and mode. Progress survives failure; incomplete attempts show only measured checkpoints and have no completed ZIP. Keep the two processes local; use a stable DJANGO_SECRET_KEY environment variable for installations requiring stable Django signatures.

### JSON API

Use normal Django CSRF protection for state-changing requests, including the cookie and X-CSRFToken header. POST a multipart file and optional provenance to /api/datasets/. GET /api/datasets/{id}/ for schema and bounded preview. POST /api/experiments/ with dataset (UUID), columns (engine role declarations), budget, paired_seeds and optional split_seed/units. POST /api/experiments/{id}/runs/ with mode and a caller-generated key. Reusing the key with a different specification or mode returns 409. GET /api/runs/{id}/, results/, report/ or export/ for status, measurements, report and verified ZIP. POST cancel/, recover/ or retry/ on the same run; include the displayed attempt UUID to reject stale controls. Oversized files return 413. The workspace is a local single-owner service.

## Shared final-test inspection history

Configure the CLI and worker with the same PostgreSQL host, port, user and database. For the project's local socket cluster, run these commands from the repository root in an activated workbench environment:

```bash
export PGHOST="$PWD/.m5/socket" PGPORT=55439 PGDATABASE=simpilot PGUSER="$(id -un)"
python manage.py migrate --noinput
python -m simpilot.audit --import-sqlite artifacts/evaluation-audit/inspections.sqlite
```

For an existing installation, stop old writers before copying the ledger. Repeat the import for each legacy working directory that has a ledger. A fresh installation needs only the migration. The importer opens SQLite read-only and can be rerun. Shared-mode paired runs require PostgreSQL so that reported prior exposure is accurate. Final runs commit the inspection before scoring, including when a later stage fails. Use the same environment in every CLI shell. Other installations can use the PostgreSQL settings described above.

### Offline CLI and unregistered bundles

For a standalone CLI run, explicitly set `SIMPILOT_LOCAL_LEDGER=/absolute/path/to/inspections.sqlite` on that invocation. Its manifest records local audit scope. Its prior history covers only that file. Import the file later with `python -m simpilot.audit --import-sqlite /absolute/path/to/inspections.sqlite` using your shared PostgreSQL settings. Repeating the import preserves the same event identity. Workers always use the shared database.

Run `python manage.py find_orphans` against the worker's database and storage directory to list published bundle names without a successful registered attempt. This read-only command waits for in-flight publication transactions and leaves the files available for investigation.

### M16 manual observation protocol

After migrating the workbench PostgreSQL database, an operator or local provider process can use the following commands. The provider accepts a signed integer sample and supplies an integer response. Charges and estimates use label units. A trajectory owns its budget and requests; request keys must be globally unique. Use one key across process or model retries.

```bash
python manage.py observation budget demo 3
python manage.py observation reserve demo demo-7 7 --estimate 2
python manage.py observation submit demo demo-7
python manage.py observation lost demo demo-7
python manage.py observation deliver demo demo-7 completed 2 --value 48
python manage.py observation status demo demo-7
```

Submission records pending work. An operator supplies the provider outcome through `deliver`. After a lost reply the reservation remains held and the charge is unknown. Use `acknowledge` if the provider confirms the request is still pending. Duplicate deliveries must agree with the original immutable receipt. To purchase a fresh repeat, reserve a new key with a new `--replicate` number after the preceding request settles.

Use `cancel` to request cancellation. An unsubmitted reservation releases immediately with a zero charge. For submitted work, report the actual terminal outcome and charge, e.g. `deliver demo demo-7 cancelled 1` or `deliver demo demo-7 failed 2`. Late measurements after cancellation remain in their original receipt and are withheld from the trajectory. An actual charge above its estimate is recorded in full and stops new reservations on that budget. The protocol is a local CLI for manual or scripted providers. A network instrument would need its own transport and reconciliation adapter.

## M19 local CPU workers

Preview CPU work on a paired configuration with `python manage.py enqueue_run --config examples/runner-smoke.json --plan-only`. Add `--mode final` to count final refits. Previewing reads the configuration and leaves the queue and inspection history untouched. Dataset and pool validation happen at submission.

To enable two simultaneous development attempts, start two separate `python manage.py run_next --watch` processes, each with `SIMPILOT_WORKER_SLOTS=2` and the same database and artifact store. Every worker on that queue should use the same setting. Leave the variable unset for the original single-slot behavior. A queued final attempt waits for current work to finish and runs alone. For an alternate shared local store, set `SIMPILOT_STORE` to the same absolute path for both workers and the web process.

## M20 local workspace directory

Apply migrations with `python manage.py migrate` using the project's PostgreSQL settings. Create your first local account with `python manage.py createsuperuser` and enter its password at the prompt. Any active signed-in account can create a workspace. Provision another local account before sharing with it. For sessions that survive restarts or span web processes, supply the same persistent `DJANGO_SECRET_KEY` through the local environment.

Open **Workspaces** in the workbench navigation, sign in, and create a named workspace. The owner can grant or revoke a viewer's access by username. Viewers can see the workspace name and its owner. Select **Open workbench** to enter a workspace. Sign-in is required for collaborative access.

### Collaborative workbench

Set `SIMPILOT_WORKSPACE_REQUIRED=1` on the web process to require authentication and workspace selection on experiment pages and APIs. Use the same PostgreSQL database and private artifact store for the worker. Keep the store outside web-server static/media roots. The original loopback single-user mode defaults to legacy records for anonymous clients. Existing records stay in that legacy scope. Workspace members select their scope through the directory and their session. Membership is checked again on every scoped request.

Owners can upload data, freeze specifications, queue or retry runs, manage viewers, and request manual measurements. Viewers can open development runs and download checksummed scientific evidence. Raw dataset previews, final runs and writes require ownership. Each workspace admits 20 uploads, 50 total attempts (including retries), and 100 reserved/spent manual label units. Submission retries with the same key recover the original attempt even at the quota. Upload storage and dataset/spec/run uniqueness are scoped by workspace. Workspace ZIPs include explicitly selected scientific files with checksums. Runtime manifests, filesystem configuration and session data are excluded.

For a manual observation, an authenticated owner sends a CSRF-protected POST to `/workspaces/<workspace-id>/observations/` with `key`, integer `sample`, and optional `replicate` (default 1). The response includes the workspace trajectory, scoped request key and remaining budget. An operator uses those returned identifiers with the existing manual delivery/reconciliation command. This adapter does not contact a paid provider.

The local HTTP test uses a real listening Django server and separate owner/viewer sessions. Public hosting, TLS configuration and third-party billing have not been tested.
