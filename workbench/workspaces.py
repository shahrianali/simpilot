"""Authenticated local workspace directory and owner-controlled membership."""
from django.conf import settings
from django.db import transaction
from django.utils.cache import add_never_cache_headers
from django.http import HttpResponseForbidden, HttpResponseNotFound
from django import forms
from django.contrib.auth import get_user_model
from django.contrib.auth.decorators import login_required
from django.db.models import Q
from django.http import HttpResponseBadRequest
from django.urls import reverse
from django.shortcuts import get_object_or_404, redirect, render
from django.views.decorators.http import require_http_methods, require_POST, require_GET

from .models import Workspace


class CreateWorkspace(forms.ModelForm):
    class Meta:
        model = Workspace
        fields = ["name"]


def visible_to(user):
    return Workspace.objects.filter(Q(owner=user) | Q(viewers=user)).distinct()


@login_required
@require_http_methods(["GET", "POST"])
def directory(request):
    form = CreateWorkspace(request.POST if request.method == "POST" else None)
    if request.method == "POST" and form.is_valid():
        workspace = form.save(commit=False)
        workspace.owner = request.user
        workspace.save()
        return redirect("workspace_detail", pk=workspace.pk)
    return render(request, "workbench/workspaces.html", {
        "form": form, "user_id": request.user.pk, "spaces": visible_to(request.user).order_by("name", "id")
    })


@login_required
@require_GET
def detail(request, pk):
    workspace = get_object_or_404(visible_to(request.user), pk=pk)
    return render_detail(request, workspace, shared=request.session.pop(f"workspace-shared-{pk}", None))


def render_detail(request, workspace, *, error=None, shared=None):
    return render(request, "workbench/workspace.html", {
        "workspace": workspace, "is_owner": workspace.owner_id == request.user.pk,
        "share_url": request.build_absolute_uri(reverse("workspace_detail", args=[workspace.pk])),
        "share_error": error, "shared": shared,
    }, status=400 if error else 200)


@login_required
@require_POST
def access(request, pk):
    workspace = get_object_or_404(Workspace, owner=request.user, pk=pk)
    action = request.POST.get("action")
    if action not in ("grant", "revoke"):
        return HttpResponseBadRequest("Choose grant or revoke.")
    username = request.POST.get("username", "").strip()
    account = get_user_model().objects.filter(username=username).first()
    if account is None:
        return render_detail(request, workspace, error="No account has that username. Check the spelling and try again.")
    if account.pk == request.user.pk:
        return HttpResponseBadRequest("The owner already has access.")
    if action == "grant":
        workspace.viewers.add(account)
        request.session[f"workspace-shared-{pk}"] = account.username
    else:
        workspace.viewers.remove(account)
    return redirect("workspace_detail", pk=pk)


@login_required
@require_POST
def enter(request, pk):
    workspace = get_object_or_404(visible_to(request.user), pk=pk)
    request.session["workspace_id"] = str(workspace.pk)
    return redirect("home")


class ScopeMiddleware:
    def __init__(self, get_response):
        self.get_response = get_response

    def __call__(self, request):
        response = self.dispatch(request)
        if settings.WORKSPACE_REQUIRED or request.path.startswith("/workspaces/") or request.user.is_authenticated:
            add_never_cache_headers(response)
        return response

    def dispatch(self, request):
        request.workspace = None
        request.viewer = False
        if request.path.startswith("/workspaces/"):
            return self.get_response(request)
        selected = request.session.get("workspace_id")
        if not selected:
            if settings.WORKSPACE_REQUIRED or request.user.is_authenticated:
                return redirect("workspaces")
            return self.get_response(request)
        if not request.user.is_authenticated:
            return HttpResponseForbidden()
        request.workspace = visible_to(request.user).filter(pk=selected).first()
        if request.workspace is None:
            return HttpResponseNotFound()
        request.viewer = request.workspace.owner_id != request.user.pk
        if request.viewer and request.method not in ("GET", "HEAD"):
            return HttpResponseForbidden()
        return self.get_response(request)


@login_required
@require_POST
@transaction.atomic
def request_observation(request, pk):
    """Owner-authorized reservation on the existing manual provider."""
    from simpilot.data import digest
    from .observation_protocol import name, open_budget, reconcile, reserve, signal
    from django.http import JsonResponse

    workspace = get_object_or_404(Workspace.objects.select_for_update(), pk=pk, owner=request.user)
    trajectory = f"workspace:{workspace.pk}"
    key = digest([trajectory, name(request.POST.get("key"))])
    open_budget(trajectory, 100)
    reserve(trajectory, key, int(request.POST["sample"]), int(request.POST.get("replicate", 1)))
    signal(trajectory, key, "submit")
    return JsonResponse(reconcile(trajectory, key))
