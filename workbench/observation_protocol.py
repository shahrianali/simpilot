"""Budgeted asynchronous integer measurements from a manually driven provider (v1)."""
from django.db import transaction
from django.db.models import F, Sum

from .models import ObservationBudget, ObservationRequest, SyntheticReceipt


def units(value, minimum=0):
    if type(value) is not int or not minimum <= value <= 2**31 - 1:
        raise ValueError(f"expected integer label units >= {minimum}")
    return value


def name(value):
    if not isinstance(value, str) or not value.strip() or len(value) > 128:
        raise ValueError("supply a nonempty identifier of at most 128 characters")
    return value


def open_budget(trajectory, limit):
    budget, _ = ObservationBudget.objects.get_or_create(
        trajectory=name(trajectory), defaults={"label_limit": units(limit)})
    if budget.label_limit != limit:
        raise ValueError("trajectory already has a different frozen budget")
    return budget


def balances(budget):
    requests = ObservationRequest.objects.filter(budget=budget)
    spent = SyntheticReceipt.objects.filter(request__budget=budget).aggregate(n=Sum("label_units"))["n"] or 0
    held = requests.filter(syntheticreceipt__isnull=True).aggregate(n=Sum("estimate"))["n"] or 0
    overruns = SyntheticReceipt.objects.filter(request__budget=budget, label_units__gt=F("request__estimate")).count()
    return dict(estimate_overruns=overruns, limit=budget.label_limit, spent=spent, reserved=held,
                available=budget.label_limit - spent - held, overrun=max(0, spent - budget.label_limit))


def lock_budget(trajectory):
    return ObservationBudget.objects.select_for_update().get(trajectory=trajectory)


@transaction.atomic
def reserve(trajectory, key, sample, replicate=1, estimate=1):
    budget = lock_budget(trajectory)
    name(key)
    units(replicate, 1)
    units(estimate, 1)
    if type(sample) is not int or not -(2**31) <= sample < 2**31:
        raise ValueError("expected a signed 32-bit sample")
    existing = ObservationRequest.objects.filter(request_key=key).first()
    if existing:
        if (existing.budget_id, existing.sample, existing.replicate, existing.estimate) != (
                budget.pk, sample, replicate, estimate):
            raise ValueError("request key already has a different action")
        return existing
    previous = ObservationRequest.objects.filter(budget=budget, sample=sample)
    if previous.filter(replicate=replicate).exists() or previous.filter(settled=False).exists():
        raise ValueError("sample already has this replicate or an outstanding action")
    balance = balances(budget)
    if balance["estimate_overruns"]:
        raise ValueError("new requests stopped after a cost overrun")
    if balance["available"] < estimate:
        raise ValueError("insufficient label budget")
    return ObservationRequest.objects.create(budget=budget, request_key=key, sample=sample,
                                            replicate=replicate, estimate=estimate)


def locked_request(trajectory, key):
    budget = lock_budget(trajectory)
    return ObservationRequest.objects.select_for_update().get(budget=budget, request_key=key)


@transaction.atomic
def signal(trajectory, key, action):
    req = locked_request(trajectory, key)
    if action == "submit" and req.state == "reserved":
        req.state = "pending"
    elif action == "acknowledge" and req.state == "unresolved":
        req.state = "pending"
    elif action == "lost" and req.state == "pending":
        req.state = "unresolved"
    elif action == "cancel" and not req.settled:
        req.cancel_requested = True
        if req.state == "reserved":
            SyntheticReceipt.objects.create(request=req, value=None, label_units=0, outcome="cancelled")
            req.settled = True
            req.state = "cancelled"
        else:
            req.state = "cancel_requested"
    elif action not in ("submit", "lost", "cancel", "acknowledge"):
        raise ValueError("unknown request signal")
    req.save(update_fields=["state", "cancel_requested", "settled"])
    return req


@transaction.atomic
def deliver(trajectory, key, outcome, charge, value=None):
    """Provider callback. A retry must reproduce the existing terminal receipt exactly."""
    req = locked_request(trajectory, key)
    units(charge)
    if outcome not in ("completed", "failed", "cancelled"):
        raise ValueError("unknown terminal outcome")
    if outcome == "completed":
        if type(value) is not int or not -(2**63) <= value < 2**63:
            raise ValueError("completed measurement requires an integer response")
    elif value is not None:
        raise ValueError("only a completed measurement carries a value")
    if req.state == "reserved":
        raise ValueError("submit the reserved action first")
    receipt, new = SyntheticReceipt.objects.get_or_create(
        request=req, defaults=dict(outcome=outcome, value=value, label_units=charge))
    if not new and (receipt.outcome, receipt.value, receipt.label_units) != (outcome, value, charge):
        raise ValueError("terminal receipt conflicts with original")
    return receipt


@transaction.atomic
def reconcile(trajectory, key):
    req = locked_request(trajectory, key)
    receipt = SyntheticReceipt.objects.filter(request=req).first()
    if receipt and not req.settled:
        req.settled = True
        req.state = receipt.outcome
        req.save(update_fields=["settled", "state"])
    return dict(request_key=key, state=req.state, trajectory=trajectory, replicate=req.replicate,
                sample=req.sample, provider="manual-integer-v1", estimate=req.estimate, cost_unit="label",
                requested_at=req.created.isoformat(), received_at=receipt.created.isoformat() if receipt else None,
                receipt=str(receipt.pk) if receipt else None, charge=receipt.label_units if receipt else None,
                value=receipt.value if receipt and not req.cancel_requested else None,
                budget=balances(req.budget))
