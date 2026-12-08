from django.core.management.base import BaseCommand, CommandError

from workbench.observations import observe


class Command(BaseCommand):
    help = "Request a synthetic square measurement using a stable retry key."

    def add_arguments(self, parser):
        parser.add_argument("request_key")
        parser.add_argument("sample", type=int)

    def handle(self, request_key, sample, **options):
        try:
            receipt = observe(request_key, sample)
        except ValueError as exc:
            raise CommandError(str(exc)) from exc
        return f"receipt={receipt.pk} value={receipt.value} charge={receipt.label_units} label unit"
