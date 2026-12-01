import uuid
from pathlib import Path

from django.core.management.base import BaseCommand, CommandError
from simpilot.reporting import read
from workbench.service import enqueue


class Command(BaseCommand):
    help = "Freeze a paired CLI config and queue an attempt."

    def add_arguments(self, parser):
        parser.add_argument("--config", type=Path, required=True)
        parser.add_argument("--mode", choices=["development","final"], default="development")
        parser.add_argument("--key", help="Local idempotency key (default: a new UUID)")

    def handle(self, *args, **opts):
        try:
            attempt = enqueue(read(opts["config"]), opts["mode"], opts["key"] or str(uuid.uuid4()))
        except (ValueError,TypeError,KeyError,OSError) as exc:
            raise CommandError(str(exc)) from exc
        return f"attempt={attempt.pk} state={attempt.state} spec={attempt.run.spec.sha256}"
