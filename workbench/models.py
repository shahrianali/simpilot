import uuid

from django.conf import settings
from django.db import models


class Entity(models.Model):
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    created = models.DateTimeField(auto_now_add=True)

    class Meta:
        abstract = True


class DatasetVersion(Entity):
    workspace = models.ForeignKey("Workspace", null=True, on_delete=models.PROTECT)
    identity = models.CharField(max_length=64)
    metadata = models.JSONField()

    class Meta:
        constraints = [models.UniqueConstraint(fields=["workspace", "identity"], nulls_distinct=False,
                                               name="ws_datasetversion_identity")]


class ExperimentSpec(Entity):
    workspace = models.ForeignKey("Workspace", null=True, on_delete=models.PROTECT)
    dataset = models.ForeignKey(DatasetVersion, on_delete=models.PROTECT)
    sha256 = models.CharField(max_length=64)
    config = models.JSONField()
    scientific_spec = models.JSONField()
    split = models.JSONField()
    prior_inspections = models.JSONField()

    class Meta:
        constraints = [models.UniqueConstraint(fields=["workspace", "sha256"], nulls_distinct=False,
                                               name="ws_experimentspec_sha256")]


class Run(Entity):
    workspace = models.ForeignKey("Workspace", null=True, on_delete=models.PROTECT)
    spec = models.ForeignKey(ExperimentSpec, on_delete=models.PROTECT)
    mode = models.CharField(max_length=16)
    submission_key = models.CharField(max_length=128)

    class Meta:
        constraints = [models.UniqueConstraint(fields=["workspace", "submission_key"], nulls_distinct=False,
                                               name="ws_run_submission_key")]


class RunAttempt(Entity):
    run = models.ForeignKey(Run, on_delete=models.PROTECT)
    number = models.PositiveIntegerField(default=1)
    state = models.CharField(max_length=16, default="queued", db_index=True)
    heartbeat = models.DateTimeField(null=True)
    cancel_requested = models.BooleanField(default=False)
    checkpoints = models.JSONField(default=list)
    stage = models.CharField(max_length=16, default="selection")
    worker_token = models.UUIDField(null=True)
    started = models.DateTimeField(null=True)
    finished = models.DateTimeField(null=True)
    error = models.TextField(blank=True)
    manifest = models.JSONField(null=True)

    class Meta:
        unique_together = [("run", "number")]



class MetricPoint(models.Model):
    attempt = models.ForeignKey(RunAttempt, on_delete=models.PROTECT)
    policy = models.CharField(max_length=32)
    seed = models.TextField()
    labels = models.PositiveIntegerField()
    predictor = models.CharField(max_length=16)
    split = models.CharField(max_length=16)
    metric = models.CharField(max_length=16)
    value = models.FloatField()

    class Meta:
        unique_together = [("attempt","policy","seed","labels","predictor","split","metric")]


class Artifact(models.Model):
    attempt = models.ForeignKey(RunAttempt, on_delete=models.PROTECT)
    path = models.TextField(unique=True)
    sha256 = models.CharField(max_length=64)
    size = models.BigIntegerField()


class EvaluationAudit(models.Model):
    attempt = models.OneToOneField(RunAttempt, on_delete=models.PROTECT)
    dataset = models.ForeignKey(DatasetVersion, on_delete=models.PROTECT)
    event = models.JSONField()


class Upload(Entity):
    workspace = models.ForeignKey("Workspace", null=True, on_delete=models.PROTECT)
    filename = models.CharField(max_length=255)
    sha256 = models.CharField(max_length=64)
    headers = models.JSONField()
    preview = models.JSONField()
    rows = models.PositiveIntegerField()
    provenance = models.CharField(max_length=500, blank=True)


class ObservationBudget(Entity):
    trajectory = models.CharField(max_length=128, unique=True)
    label_limit = models.PositiveIntegerField()


class ObservationRequest(Entity):
    budget = models.ForeignKey(ObservationBudget, null=True, on_delete=models.PROTECT)
    replicate = models.PositiveIntegerField(default=1)
    estimate = models.PositiveIntegerField(default=1)
    state = models.CharField(max_length=20, default="reserved")
    cancel_requested = models.BooleanField(default=False)

    class Meta:
        constraints = [models.UniqueConstraint(fields=["budget", "sample", "replicate"],
                                                name="unique_measurement_replicate")]

    request_key = models.CharField(max_length=128, unique=True)
    sample = models.IntegerField()
    settled = models.BooleanField(default=False)


class SyntheticReceipt(Entity):
    request = models.OneToOneField(ObservationRequest, on_delete=models.PROTECT)
    outcome = models.CharField(max_length=12, default="completed")
    value = models.BigIntegerField(null=True)
    label_units = models.PositiveIntegerField(default=1)


class Workspace(Entity):
    name = models.CharField(max_length=120)
    owner = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.PROTECT,
                              related_name="owned_workspaces")
    viewers = models.ManyToManyField(settings.AUTH_USER_MODEL, related_name="shared_workspaces",
                                     blank=True)
