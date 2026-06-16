"""
URL configuration for config project.

The `urlpatterns` list routes URLs to views. For more information please see:
    https://docs.djangoproject.com/en/6.0/topics/http/urls/
Examples:
Function views
    1. Add an import:  from my_app import views
    2. Add a URL to urlpatterns:  path('', views.home, name='home')
Class-based views
    1. Add an import:  from other_app.views import Home
    2. Add a URL to urlpatterns:  path('', Home.as_view(), name='home')
Including another URLconf
    1. Import the include() function: from django.urls import include, path
    2. Add a URL to urlpatterns:  path('blog/', include('blog.urls'))
"""
import os

from django.contrib import admin
from django.http import HttpResponse
from django.urls import path


def _dev_home(_request):
    """Локальная подсказка: UI демо живёт на vision-service, не на Django."""
    base = os.environ.get("VISION_SERVICE_URL", "http://127.0.0.1:8002").rstrip("/")
    body = f"""<!doctype html>
<html lang="ru"><head><meta charset="utf-8"/><title>CV_Atom — локально</title>
<style>body{{font-family:system-ui,sans-serif;max-width:42rem;margin:2rem auto;padding:0 1rem;line-height:1.5}}
a{{color:#2563eb}} code{{background:#f1f5f9;padding:0 .2rem;border-radius:4px}}</style></head><body>
<h1>Backend (Django)</h1>
<p>Это только API и админка. Демо-камеры, Live, People — на <strong>vision-service</strong>:</p>
<ul>
  <li><a href="{base}/demo">Главная демо</a> — <code>{base}/demo</code></li>
  <li><a href="{base}/demo/cameras">Камеры / collect</a></li>
  <li><a href="{base}/demo/live">Live</a></li>
  <li><a href="{base}/demo/people">People</a></li>
  <li><a href="{base}/docs">OpenAPI (docs)</a></li>
</ul>
<p>Админ Django: <a href="/admin/">/admin/</a></p>
</body></html>"""
    return HttpResponse(body, content_type="text/html; charset=utf-8")


urlpatterns = [
    path("", _dev_home),
    path("admin/", admin.site.urls),
]
