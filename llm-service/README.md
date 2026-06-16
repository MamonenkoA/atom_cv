## llm-service (operator AI assistant)

Отдельный слой поверх **vision-service**: read-only контекст, ответы **строго JSON**, `temperature=0`, retry + fallback + cache.

### Quick start

```powershell
ollama pull llama3.2

cd d:\CV_Atom\vision-service
python -m uvicorn app.main:app --host 127.0.0.1 --port 8002

cd d:\CV_Atom\llm-service
python -m pip install -r .\requirements.txt
$env:VISION_SERVICE_URL = "http://127.0.0.1:8002"
$env:OLLAMA_MODEL = "llama3.2"
python -m uvicorn app.main:app --host 127.0.0.1 --port 8010 --reload
```

Demo: http://127.0.0.1:8002/demo/people → **Analyze all unlabeled**, **AI Review**

Smoke:

```powershell
cd d:\CV_Atom\llm-service
python .\tools\smoke_llm_pipeline.py
```

### `/analyze-candidate` contract (v1)

```json
{
  "schema_version": "1.0",
  "candidate_id": "cand_…",
  "updated_at": "ISO timestamp",
  "priority": "high | medium | low",
  "quality": "good | medium | poor",
  "suggested_action": "review | label | collect_more | merge | ignore",
  "possible_duplicates": ["candidate_id"],
  "confidence": 0.0,
  "reason": "короткое объяснение",
  "from_cache": false,
  "fallback": false
}
```

Поведение:
- **Retry**: до 2 повторов при невалидном JSON (`OLLAMA_JSON_RETRIES`)
- **Fallback**: эвристики по samples/scores/status, если Ollama недоступна
- **confidence &lt; 0.5** → `suggested_action` принудительно `review`
- **Кеш**: ключ `candidate_id|updated_at` → `data/analyze_cache.json`
- **Логи**: `data/logs/analyze_YYYYMMDD.jsonl` (input/output, duration_ms, errors)

### Endpoints

| Method | Path | Описание |
|--------|------|----------|
| GET | `/health` | Ollama + vision-service |
| POST | `/analyze-candidate` | `{ "candidate_id", "force_refresh"? }` |
| POST | `/analyze-unlabeled` | Batch по unlabeled + cache |
| POST | `/summarize-session` | Сводка IP-сессии |
| POST | `/suggest-merge` | Подсказки merge |

### Env

| Variable | Default |
|----------|---------|
| `VISION_SERVICE_URL` | `http://127.0.0.1:8002` |
| `OLLAMA_BASE_URL` | `http://127.0.0.1:11434` |
| `OLLAMA_MODEL` | `llama3.2` |
| `OLLAMA_TIMEOUT_S` | `120` |
| `OLLAMA_JSON_RETRIES` | `2` |
| `LLM_CACHE_TTL_S` | `0` (только invalidate по `updated_at`) |
| `LLM_CORS_ORIGINS` | `http://127.0.0.1:8002,…` |

### Не входит в этап

- Изменения vision-service / CV pipeline
- Авто merge/label
- Multimodal / агенты
