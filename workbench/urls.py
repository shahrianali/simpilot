from django.urls import path
from . import web, results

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
