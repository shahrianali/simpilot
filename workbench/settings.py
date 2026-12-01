import os
from secrets import token_urlsafe
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
SECRET_KEY = os.environ.get("DJANGO_SECRET_KEY") or token_urlsafe(48)
INSTALLED_APPS = ["workbench"]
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
STORE = BASE_DIR / ".m5" / "store"

ROOT_URLCONF = "workbench.urls"
ALLOWED_HOSTS = ["localhost","127.0.0.1","[::1]"]
MIDDLEWARE = ["django.middleware.security.SecurityMiddleware","workbench.web.InputErrors",
              "django.middleware.csrf.CsrfViewMiddleware","django.middleware.clickjacking.XFrameOptionsMiddleware"]
TEMPLATES = [{"BACKEND":"django.template.backends.django.DjangoTemplates","APP_DIRS":True}]
DATA_UPLOAD_MAX_MEMORY_SIZE = 10*1024**2+65536
FILE_UPLOAD_MAX_MEMORY_SIZE = 256*1024
