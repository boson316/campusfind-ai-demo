# CampusFind AI Demo

智慧校園失物招領系統公開展示版。系統把校園內零散的失物資訊集中到 Web Demo，支援圖片上傳、AI 輔助分類、人工覆核、公告搜尋與 SQLite 持久化。

簡版規格見 `PRD.md`。

## 核心流程

1. 拾獲者將物品送至學校失物招領區，或在雲端上傳圖片。
2. 上傳時填寫地點、樓層與補充說明。
3. 系統使用 YOLOv8n 判斷圖片是否為遺失物，並產生物品分類標籤。
4. 使用者可依分類標籤或關鍵字搜尋失物圖片。
5. 管理端處理待審、公告中、已認領、過期下架與資料保存期限。

## 主要模組

- **實體失物招領**：學校失物招領區、合作社 10 元禮券獎勵機制。
- **雲端上傳網頁**：圖片、地點、樓層、補充說明。
- **圖片處理與比對**：圖片標籤化、雲端圖片與實體物品比對。
- **AI 辨識系統**：YOLOv8n 物品分類與失物判別。
- **雲端網站**：分類瀏覽、關鍵字搜尋、圖片查看。
- **後續資料處理**：圖片清理、無人認領資料清理、保存期限控管。

## Demo 實作狀態

- `src/app.py` 已提供純 Python domain layer：圖片上傳、待審案件、AI backend dispatcher、分類/關鍵字搜尋、狀態變更稽核、管理覆核、保存期限、敏感資訊處理與獎勵防弊。
- `src/web.py` 已提供 FastAPI 單頁 Demo：可上傳圖片、查看 AI 標籤、管理覆核、公告搜尋與更新案件狀態。
- `src/repository.py` 已提供 SQLite 持久化：案件存於 `data/lost_items.sqlite3`，重啟 server 後不會消失；稽核紀錄存於 `audit_logs`。
- 圖片會以 UUID 檔名存到 `storage/uploads/`，並透過 `/uploads/...` 在網頁預覽。
- 一般使用者查詢只會回傳 `公告中` 案件；管理端可看到完整案件狀態。
- AI 預設使用 deterministic stub 保持 CI 與 Demo 可重現；設定 `LOST_FOUND_AI_BACKEND=yolov8n` 並安裝 `requirements-yolo.txt` 後會載入 Ultralytics YOLOv8n。
- 低信心、未分類、非失物判定或含學生證、身分證、臉部、身分字號等敏感線索的圖片會進人工覆核或校方處理。
- 這個 repo 是公開 Demo 版，只保留執行、測試與部署必要檔案。

## 啟動網頁 Demo

```powershell
cd campusfind-ai-demo
$env:LOST_FOUND_ADMIN_TOKEN="demo-admin"
python -m uvicorn src.web:app --reload --host 127.0.0.1 --port 8000
```

打開瀏覽器：

- 網頁操作：`http://127.0.0.1:8000/`
- API 查詢：`http://127.0.0.1:8000/api/cases`
- 健康檢查：`http://127.0.0.1:8000/healthz`
- 上架 readiness：`http://127.0.0.1:8000/readyz`

預設資料與圖片路徑：

- SQLite：`data/lost_items.sqlite3`
- 上傳圖片：`storage/uploads/`
- 圖片預覽 URL：`http://127.0.0.1:8000/uploads/<uuid>.jpg`
- 管理 token：環境變數 `LOST_FOUND_ADMIN_TOKEN`，未設定時預設 `demo-admin`

操作流程：

1. 在「上傳失物」選圖片，填地點、樓層、補充說明後送出。
2. 案件會先建立為 `待審`，並依 `LOST_FOUND_AI_BACKEND` 自動跑 deterministic stub 或 YOLOv8n 產生標籤。
3. 到「管理覆核」輸入管理 token，按「覆核通過公告」。
4. 回到「公告搜尋」，用分類或關鍵字搜尋公告中的案件。

## 接真 YOLOv8n

預設不下載模型，方便 CI 與課堂 Demo 穩定重跑。要改用真 YOLOv8n：

```powershell
cd campusfind-ai-demo
pip install -r requirements-yolo.txt
$env:LOST_FOUND_AI_BACKEND="yolov8n"
$env:LOST_FOUND_AI_MODEL_PATH="yolov8n.pt"
$env:LOST_FOUND_AI_DEVICE="cpu"
python -m uvicorn src.web:app --reload --host 127.0.0.1 --port 8000
```

設定說明：

- `LOST_FOUND_AI_BACKEND`：預設 `stub`；真模型用 `yolov8n`。
- `LOST_FOUND_AI_MODEL_PATH`：預設 `yolov8n.pt`，Ultralytics 會在首次執行時下載權重；也可指定已下載權重路徑。
- `LOST_FOUND_AI_DEVICE`：預設 `cpu`；有 CUDA 環境可改 `cuda:0`。
- `LOST_FOUND_AI_CONFIDENCE_THRESHOLD`：預設 `0.25`，低於門檻的 detection 不採用。

## 雲端部署

正式上架建議使用 Docker，並掛 persistent volume：

- `/app/data`
- `/app/storage/uploads`

Production 必須設定：

```bash
APP_ENV=production
LOST_FOUND_ADMIN_TOKEN=<long-random-token>
LOST_FOUND_DB_PATH=/app/data/lost_items.sqlite3
LOST_FOUND_UPLOAD_DIR=/app/storage/uploads
LOST_FOUND_AI_BACKEND=stub
LOST_FOUND_AI_DEVICE=cpu
```

完整部署步驟見 `DEPLOYMENT.md`。環境變數範本見 `env.example`。

## 技術選型

- 後端：Python、FastAPI
- 前端：HTML、CSS、JavaScript
- 模型：deterministic stub 或 Ultralytics YOLOv8n
- Demo 資料庫：SQLite
- 正式資料庫目標：PostgreSQL

## 隱私與治理

- 實體失物與圖片保存 6 個月，依民法第 805 條保障失主權益。
- 僅上傳圖片、未送交實體失物者，圖片預設保留三個星期。
- 學生證、身分證等特殊案件交由學務處處理。
- 照片、身分字號等個資需進行馬賽克處理。
- Demo 階段僅作課程與競賽展示；正式上線需校方同意與資安、法律、校規評估。

## 驗證

```powershell
pytest -q
pytest --cov=src --cov-fail-under=70 -q
```
