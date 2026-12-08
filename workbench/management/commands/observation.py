import json

from django.core.management.base import BaseCommand, CommandError
from django.core.exceptions import ObjectDoesNotExist

from workbench.observation_protocol import balances, deliver, open_budget, reconcile, reserve, signal


class Command(BaseCommand):
    help = "Manage budgeted manual integer observations; charges are in label units."

    def add_arguments(self, parser):
        commands = parser.add_subparsers(dest="action", required=True)
        for action in ("budget", "reserve", "submit", "lost", "acknowledge", "cancel", "deliver", "status"):
            sub = commands.add_parser(action)
            sub.add_argument("trajectory")
            if action == "budget":
                sub.add_argument("limit", type=int)
            else:
                sub.add_argument("key")
            if action == "reserve":
                sub.add_argument("sample", type=int)
                sub.add_argument("--replicate", type=int, default=1)
                sub.add_argument("--estimate", type=int, default=1)
            if action == "deliver":
                sub.add_argument("outcome", choices=("completed", "failed", "cancelled"))
                sub.add_argument("charge", type=int)
                sub.add_argument("--value", type=int)

    def handle(self, action, trajectory, **opts):
        try:
            if action == "budget":
                return json.dumps(balances(open_budget(trajectory, opts["limit"])))
            key = opts["key"]
            if action == "reserve":
                reserve(trajectory, key, opts["sample"], opts["replicate"], opts["estimate"])
            elif action == "deliver":
                deliver(trajectory, key, opts["outcome"], opts["charge"], opts.get("value"))
            elif action != "status":
                signal(trajectory, key, action)
            return json.dumps(reconcile(trajectory, key))
        except (ValueError, ObjectDoesNotExist) as exc:
            raise CommandError(str(exc)) from exc
