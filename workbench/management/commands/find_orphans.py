import uuid

from django.core.management.base import BaseCommand
from django.db import transaction

from workbench.models import RunAttempt
from workbench.storage import ArtifactStore


class Command(BaseCommand):
    help = "List unregistered attempt bundles. Leaves all files and records intact."

    def handle(self, **options):
        for name in ArtifactStore().published_names():
            try:
                identifier = uuid.UUID(name)
            except ValueError:
                self.stdout.write(name)
                continue
            # A publisher holds this row lock across rename and registration.
            with transaction.atomic():
                attempt = RunAttempt.objects.select_for_update().filter(pk=identifier).first()
                if str(identifier) != name or not attempt or attempt.state != "succeeded" or not attempt.manifest:
                    self.stdout.write(name)
