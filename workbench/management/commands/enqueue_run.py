import json
import uuid
from pathlib import Path

from django.core.management.base import BaseCommand, CommandError
from simpilot.engine import validate_protocol
from simpilot.policies import resolve_policies
from simpilot.reporting import read
from workbench.service import enqueue


class Command(BaseCommand):
    help = "Freeze a paired CLI config and queue an attempt."

    def add_arguments(self, parser):
        parser.add_argument("--config", type=Path, required=True)
        parser.add_argument("--mode", choices=["development","final"], default="development")
        parser.add_argument("--plan-only", action="store_true", help="Estimate paired work without queuing a run.")
        parser.add_argument("--key", help="Local idempotency key (default: a new UUID)")

    def handle(self, *args, **opts):
        try:
            config = read(opts["config"])
            if opts["plan_only"]:
                budget, seeds = config["budget"], config["paired_seeds"]
                # Count requested work before ingest. Actual pool capacity is checked on submission.
                validate_protocol(budget, seeds, budget["total"])
                trajectories = len(seeds) * len(resolve_policies(config))
                rounds = (budget["total"] - budget["initial"] + budget["batch"] - 1) // budget["batch"]
                fits = trajectories * (1 + rounds)
                return json.dumps(dict(trajectories=trajectories, development_fits=fits,
                                       acquisition_batches=trajectories*rounds,
                                       final_refits=fits if opts["mode"] == "final" else 0,
                                       logical_labels=trajectories*budget["total"], external_requests=0))
            attempt = enqueue(config, opts["mode"], opts["key"] or str(uuid.uuid4()))
        except (ValueError,TypeError,KeyError,OSError) as exc:
            raise CommandError(str(exc)) from exc
        return f"attempt={attempt.pk} state={attempt.state} spec={attempt.run.spec.sha256}"
