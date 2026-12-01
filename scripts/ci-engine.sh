#!/usr/bin/env bash
set -euo pipefail

python -m unittest discover -s tests -v
bundle_root=$(mktemp -d)
trap 'rm -rf -- "$bundle_root"' EXIT
python -m simpilot validate --config examples/runner-smoke.json --out "$bundle_root/check"
python -m simpilot run --config examples/runner-smoke.json --mode development --out "$bundle_root/run"
python -m simpilot reproduce --bundle "$bundle_root/run" --out "$bundle_root/repeat"
cmp "$bundle_root/run/acquisitions.jsonl" "$bundle_root/repeat/acquisitions.jsonl"
