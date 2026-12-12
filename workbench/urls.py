from django.urls import path
from django.views.generic import TemplateView
from django.contrib.auth.views import LoginView, LogoutView
from . import web, results, workspaces

urlpatterns = [path("",web.home,name="home"), path("experiments/<uuid:pk>/",web.spec_page,name="spec")]
for prefix, alias in [("", ""),("api/", "api_")]:
    for route,view,name in [
        ("datasets/",web.upload,"upload"),("datasets/<uuid:pk>/",web.inspect,"inspect"),
        ("experiments/",web.experiment,"experiment"),("experiments/<uuid:pk>/runs/",web.submission,"submit"),
        ("runs/<uuid:pk>/",web.run_page,"run"),("runs/<uuid:pk>/results/",results.results,"results"),
        ("runs/<uuid:pk>/report/",results.report,"report"),("runs/<uuid:pk>/export/",results.export,"export"),
        ("runs/<uuid:pk>/chart/<str:split>/",results.chart,"chart")]:
        urlpatterns.append(path(prefix+route,view,name=alias+name))
    for action in ("cancel","retry","recover"):
        urlpatterns.append(path(prefix+"runs/<uuid:pk>/"+action+"/",web.action,{"action":action},name=alias+action))

urlpatterns += [
    path("guide/", TemplateView.as_view(template_name="workbench/guide.html"), name="guide"),
    path("datasets/example/", web.example, name="example"),
    path("workspaces/login/", LoginView.as_view(template_name="workbench/login.html"), name="workspace_login"),
    path("workspaces/logout/", LogoutView.as_view(), name="workspace_logout"),
    path("workspaces/", workspaces.directory, name="workspaces"),
    path("workspaces/<uuid:pk>/", workspaces.detail, name="workspace_detail"),
    path("workspaces/<uuid:pk>/observations/", workspaces.request_observation, name="workspace_observation"),
    path("workspaces/<uuid:pk>/enter/", workspaces.enter, name="workspace_enter"),
    path("workspaces/<uuid:pk>/access/", workspaces.access, name="workspace_access"),
]
