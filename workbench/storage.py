"""Filesystem boundary for immutable attempt bundles."""
from django.conf import settings


class ArtifactStore:
    def __init__(self):
        self.root = settings.STORE

    def staging(self, attempt, token):
        return self.root / "staging" / f"{attempt}-{token}"

    def key(self, attempt, name):
        return f"attempts/{attempt}/{name}"

    def publish(self, stage, attempt):
        destination = self.root / "attempts" / str(attempt)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            raise FileExistsError(destination)
        stage.rename(destination)

    def path(self, key):
        return self.root / key

    def published_names(self):
        directory = self.root / "attempts"
        return sorted(p.name for p in directory.iterdir()) if directory.exists() else []
