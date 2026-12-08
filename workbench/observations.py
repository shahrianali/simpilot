"""First M16 adapter: a local synthetic provider with durable idempotency receipts."""
from .models import ObservationRequest, SyntheticReceipt


def synthetic_measurement(request):
    # The receipt is the provider's debit. Its unique request ID covers concurrent submissions.
    receipt, _ = SyntheticReceipt.objects.get_or_create(
        request=request, defaults={"value": request.sample ** 2, "label_units": 1})
    return receipt


def observe(request_key, sample):
    if not isinstance(request_key, str) or not request_key.strip() or len(request_key) > 128:
        raise ValueError("supply a nonempty request key of at most 128 characters")
    if type(sample) is not int or not -(2**31) <= sample < 2**31:
        raise ValueError("synthetic sample must be a signed 32-bit integer")
    request, _ = ObservationRequest.objects.get_or_create(
        request_key=request_key, defaults={"sample": sample})
    if request.budget_id is not None:
        raise ValueError("this request belongs to a budgeted trajectory")
    if request.sample != sample:
        raise ValueError("this request key already identifies another sample")
    # Recover the original provider response first, including after a lost reply.
    receipt = SyntheticReceipt.objects.filter(request=request).first()
    if receipt is None:
        receipt = synthetic_measurement(request)
    if not request.settled:
        ObservationRequest.objects.filter(pk=request.pk).update(settled=True)
    return receipt
