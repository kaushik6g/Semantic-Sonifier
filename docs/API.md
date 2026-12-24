# HTTP interface

Start locally with `python -m uvicorn src.api.app:app --host 127.0.0.1 --port 8000`. Interactive schemas are at /docs. The legacy GET /, GET /health, POST /process?duration=10 and GET /audio/{file_id} retain their response fields. Legacy uploads are capped at 32 MiB. The new routes require Python 3.10+ and Pydantic 2.10+.

| Method and route | Input and behavior |
| --- | --- |
| GET /api/v2/health | Feature switches and external-context setting |
| GET /api/v2/models | Configured identifiers. Add ?probe=true to contact configured providers |
| POST /api/v2/analyze | Multipart image and optional options JSON string. JPEG or PNG up to 8 MiB and 16 megapixels |
| POST /api/v2/interpret | JSON caption and mood_scores plus optional settings. No image required |
| POST /api/v2/refine | Same JSON with previous Scene and instruction. Requests intelligent mode |
| POST /api/v2/evaluate | JSON containing request and scene. Requires evaluation enabled |
| GET /api/v2/preferences | Active session preferences |
| PUT /api/v2/preferences | Merge explicitly supplied fields. Use null for optional scalar fields or [] for lists to clear them |
| DELETE /api/v2/memory | Remove summaries and preferences |

```python
import requests, secrets
base = "http://127.0.0.1:8000/api/v2"
headers = {"X-Session-Key": secrets.token_hex(32)}
payload = {
    "mode": "intelligent", "provider": "ollama",
    "caption": "Rain on a quiet street", "mood_scores": {"calm": 0.6, "dark": 0.3},
    "preferences": {"energy": 0.25, "atmosphere": "peaceful"}, "rag": True
}
response = requests.post(base + "/interpret", headers=headers, json=payload, timeout=130)
response.raise_for_status()
result = response.json()
print(result["mode"], result["warnings"], result["scene"])
```

The image route accepts the same options except caption and mood_scores, which come from local models. Preferences also support genres, instruments, environment and description. Memory requires MEMORY_ENABLED=true and a unique, secret 64-character lowercase hexadecimal key per session. Omit the header for stateless analysis.

The response includes caption, primary_mood, mood_scores, mode, optional rule_prompt and scene, sources, warnings, metrics, tools, evaluation and refinements. A 200 with legacy mode and warnings indicates degraded analysis. Disabled session or scoring endpoints return 403. Invalid size, type and content use 413, 415 and 422. Capacity and vision failures use 503, deadlines use 504. Inspect detail on errors.
