import os
from secrets import token_urlsafe
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
SECRET_KEY = os.environ.get("DJANGO_SECRET_KEY") or token_urlsafe(48)
INSTALLED_APPS = ["django.contrib.contenttypes", "django.contrib.auth", "django.contrib.sessions", "workbench"]
LOGIN_URL = "workspace_login"
LOGIN_REDIRECT_URL = "workspaces"
LOGOUT_REDIRECT_URL = "workspace_login"
DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"
USE_TZ = True
DATABASES = {"default": {
    "ENGINE": "django.db.backends.postgresql",
    "NAME": os.environ.get("PGDATABASE", "simpilot"),
    "USER": os.environ.get("PGUSER", "simpilot"),
    "PASSWORD": os.environ.get("PGPASSWORD", ""),
    "HOST": os.environ.get("PGHOST", "127.0.0.1"),
    "PORT": os.environ.get("PGPORT", "55432"),
}}
STORE = Path(os.environ.get("SIMPILOT_STORE", BASE_DIR / ".m5" / "store"))
WORKER_SLOTS = int(os.environ.get("SIMPILOT_WORKER_SLOTS", "1"))
if WORKER_SLOTS not in (1, 2):
    raise ValueError("SIMPILOT_WORKER_SLOTS must be 1 or 2")

WORKSPACE_REQUIRED = os.environ.get("SIMPILOT_WORKSPACE_REQUIRED", "0") == "1"
ROOT_URLCONF = "workbench.urls"
ALLOWED_HOSTS = ["localhost","127.0.0.1","[::1]"]
MIDDLEWARE = ["django.middleware.security.SecurityMiddleware","workbench.web.InputErrors",
              "django.contrib.sessions.middleware.SessionMiddleware",
              "django.contrib.auth.middleware.AuthenticationMiddleware",
              "django.middleware.csrf.CsrfViewMiddleware","workbench.workspaces.ScopeMiddleware","django.middleware.clickjacking.XFrameOptionsMiddleware"]
TEMPLATES = [{"BACKEND":"django.template.backends.django.DjangoTemplates","APP_DIRS":True}]
DATA_UPLOAD_MAX_MEMORY_SIZE = 10*1024**2+65536
FILE_UPLOAD_MAX_MEMORY_SIZE = 256*1024
