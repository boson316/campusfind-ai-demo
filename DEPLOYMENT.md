# Deployment — CampusFind AI

## Production Requirements

- Python 3.10+ or Docker.
- Persistent disk/volume for:
  - `/app/data`
  - `/app/storage/uploads`
- Required environment variable:
  - `LOST_FOUND_ADMIN_TOKEN`: use a long random value, never `demo-admin`.

## Environment Variables

See `env.example`.

| Name | Purpose | Production value |
| --- | --- | --- |
| `APP_ENV` | Runtime mode | `production` |
| `APP_VERSION` | Version shown by `/healthz` | release tag or commit |
| `LOST_FOUND_ADMIN_TOKEN` | Admin review/status token | long random secret |
| `LOST_FOUND_DB_PATH` | SQLite DB path | `/app/data/lost_items.sqlite3` |
| `LOST_FOUND_UPLOAD_DIR` | Upload directory | `/app/storage/uploads` |
| `LOST_FOUND_MAX_UPLOAD_BYTES` | Upload size limit | `5242880` |
| `LOST_FOUND_ALLOWED_IMAGE_TYPES` | Accepted MIME types | `image/jpeg,image/png,image/webp` |
| `LOST_FOUND_AI_BACKEND` | AI inference backend | `stub` or `yolov8n` |
| `LOST_FOUND_AI_MODEL_PATH` | YOLO model path | `yolov8n.pt` or mounted model path |
| `LOST_FOUND_AI_DEVICE` | YOLO device placement | `cpu` or `cuda:0` |
| `LOST_FOUND_AI_CONFIDENCE_THRESHOLD` | YOLO detection threshold | `0.25` |
| `PORT` | HTTP port | platform provided or `8000` |

## Docker

```powershell
cd "c:\Users\User\Documents\code\校園失物招領系統"
$env:LOST_FOUND_ADMIN_TOKEN="replace-with-a-long-random-token"
docker compose up --build -d
```

To include the real YOLOv8n runtime in the image:

```powershell
$env:INSTALL_YOLO="1"
$env:LOST_FOUND_AI_BACKEND="yolov8n"
$env:LOST_FOUND_AI_DEVICE="cpu"
docker compose up --build -d
```

Open:

- `http://127.0.0.1:8000/`
- `http://127.0.0.1:8000/healthz`
- `http://127.0.0.1:8000/readyz`

## Generic Cloud Deploy

1. Connect GitHub repo: `https://github.com/boson316/campusfind-ai`.
2. Use Docker build from `Dockerfile`.
3. Add persistent volumes:
   - `/app/data`
   - `/app/storage/uploads`
4. Set environment variables from `env.example`.
5. Health check path: `/readyz`.
6. Start command if the platform does not use Docker `CMD`:

```bash
uvicorn src.web:app --host 0.0.0.0 --port ${PORT:-8000}
```

## Preflight Checklist

- `APP_ENV=production`.
- `LOST_FOUND_ADMIN_TOKEN` is not `demo-admin`.
- `/readyz` returns `{"status":"ready","database":true,"storage":true}`.
- Upload creates files under the persistent upload volume.
- Restart the service and verify uploaded cases still exist.
- If `LOST_FOUND_AI_BACKEND=yolov8n`, `requirements-yolo.txt` is installed and the model path is readable.
- `pytest -q` and Gate checks pass before tagging a release.

## Known Production Limits

- SQLite is acceptable for competition Demo and small traffic, but not ideal for high-concurrency multi-admin production.
- Admin token is a minimal gate, not SSO or RBAC.
- YOLOv8n is opt-in. The default `stub` backend keeps CI and competition demos deterministic; real inference depends on Ultralytics weights/runtime availability.
