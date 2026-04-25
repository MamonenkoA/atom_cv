## vision-service (integration-ready)

### Quick start
```powershell
cd d:\CV_Atom\vision-service
python -m pip install -r .\requirements.txt
python -m uvicorn app.main:app --host 127.0.0.1 --port 8002 --reload
```

OpenAPI: http://127.0.0.1:8002/docs

### Integration contract (main project)
Единый контракт для интеграции — это `observations[]`.

- `POST /v1/observe` возвращает `observations[]` и делает anti-spam (debounce) по `track_id`.
- `POST /v1/identify` также возвращает `observations[]` (в том же формате) + дополнительно `items[]` для отладки и обратной совместимости.

Main project должен парсить только `observations[]`.

### Known / Unknown
Если совпадение ниже порога:
- `person.is_known = false`
- `person.person_id = null`
- `person.label = "unknown"`
- `person.match_score` заполняется (если есть), чтобы отличать “почти попал” от “совсем нет”.

### Unknown clustering (для последующего назначения личности)
Когда сервис видит unknown, он записывает embedding в persistent unknown-базу и возвращает:
- `person.unknown_id` (stable id кластера неизвестного человека)

Дополнительно сервис сохраняет несколько последних снимков (crop человека) на диск, чтобы удобно назначать имя.

Эндпоинты:
- `GET /v1/unknowns` — список unknown кластеров и количество samples
- `GET /v1/unknowns/{unknown_id}/samples` — список последних снимков unknown (URL на JPEG)
- `POST /v1/unknowns/assign` — назначить unknown кластер существующему сотруднику (`person_id`) или создать нового (`label`)
- `POST /v1/unknowns/forget` — удалить unknown кластер

### Anti-spam (emit_interval_ms)
Параметр `emit_interval_ms` (по умолчанию `2000`) задаёт минимальный интервал выдачи observations для одного и того же `track_id`.

Дополнительно:
- если identity изменилась (например, `unknown -> known`, или A -> B), observation выпускается сразу, не дожидаясь интервала.

### Endpoints
Сохраняем совместимость:
- `GET /v1/people`
- `POST /v1/people/enroll`
- `POST /v1/identify`

Новый endpoint:
- `POST /v1/observe`

### /v1/people/enroll (multi-photo)
Формат multipart:
- `file` (одно фото) или `files` (несколько фото)
- `label` (создать нового или добавить по label)
- `person_id` (добавить embeddings в существующего)

Пример (одно фото):
```powershell
curl.exe -X POST "http://127.0.0.1:8002/v1/people/enroll" ^
  -F "file=@ivan1.jpg" ^
  -F "label=Ivan Petrov"
```

Пример (несколько фото):
```powershell
curl.exe -X POST "http://127.0.0.1:8002/v1/people/enroll" ^
  -F "files=@ivan1.jpg" ^
  -F "files=@ivan2.jpg" ^
  -F "label=Ivan Petrov"
```

### /v1/observe (recommended for presence)
Вход: multipart image + контекст
- `file` (image)
- `camera_id` (required)
- `zone_id` (optional)
- `source_id` (optional)
- `job_id` (optional)
- `timestamp` (optional; ISO-8601 string, иначе сервер ставит текущий UTC)
- `meta` (optional; JSON object as string)
- `min_similarity` (default 0.75)
- `match_mode` (`best` | `mean`)
- `emit_interval_ms` (default 2000)

Пример:
```powershell
curl.exe -X POST "http://127.0.0.1:8002/v1/observe" ^
  -F "file=@frame.jpg" ^
  -F "camera_id=entrance_cam_1" ^
  -F "zone_id=office_entry" ^
  -F "source_id=webcam_0" ^
  -F "emit_interval_ms=2000" ^
  -F "min_similarity=0.75" ^
  -F "meta={\"source\":\"vision-service\"}"
```

Ответ: `observations[]`.

### /v1/identify (debug + compatibility)
Входные параметры совместимы с `/v1/observe`, плюс:
- `frame_stride` (video)
- `max_items`

В ответе:
- `items[]` (детальные bbox/score по кадрам)
- `observations[]` (нормализованный контракт для интеграции)

### Local webcam (tools)
Enroll с вебкамеры:
```powershell
python .\tools\enroll_from_webcam.py --base-url http://127.0.0.1:8002 --label "Ivan"
```

Observe с вебкамеры:
```powershell
python .\tools\webcam_client.py --base-url http://127.0.0.1:8002 --mode observe --camera-id webcam_0 --emit-interval-ms 2000 --show
```
