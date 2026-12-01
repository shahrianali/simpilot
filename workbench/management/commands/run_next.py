from time import sleep

from django.core.management.base import BaseCommand, CommandError
from django.db import close_old_connections

from workbench.service import claim, run_claimed


class Command(BaseCommand):
    help = "Claim and execute at most one local attempt."

    def add_arguments(self, parser):
        parser.add_argument("--watch", action="store_true", help="Stay available for web submissions.")

    def handle(self, *args, **opts):
        if not opts["watch"]:
            return self.process_one() or "No claimable attempt."
        while True:
            close_old_connections()
            try:
                result = self.process_one()
            except CommandError as exc:
                self.stderr.write(str(exc))
                continue
            if result:
                self.stdout.write(result)
            else:
                sleep(2)

    def process_one(self):
        attempt = claim()
        if attempt is None:
            return None
        try:
            run_claimed(attempt)
        except Exception as exc:
            raise CommandError(f"attempt={attempt.pk}: {exc}") from exc
        attempt.refresh_from_db(fields=["state"])
        return f"attempt={attempt.pk} state={attempt.state}"
