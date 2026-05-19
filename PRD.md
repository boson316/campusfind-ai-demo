# PRD — CampusFind AI Demo

## 1. 專案目標

CampusFind AI Demo 是智慧校園失物招領系統的公開展示版。目標是示範一個可操作的 Web 流程：上傳失物圖片、AI 輔助分類、人工覆核、公告搜尋與資料持久化。

## 2. 使用者

- 拾獲失物並願意上傳資訊的人。
- 想查詢失物公告的學生或教職員。
- 負責覆核、公告、認領與下架的管理者。

## 3. Demo 範圍

In scope：

- 圖片、地點、樓層、補充說明上傳。
- SQLite 保存案件與稽核紀錄。
- 圖片保存至 `storage/uploads/`。
- AI 輔助輸出 `label`、`confidence`、`is_lost_item`。
- 管理端覆核、公告、退回待審、認領、下架。
- 公告中案件的分類與關鍵字搜尋。
- 敏感資訊、低信心、未分類或非失物判定進人工覆核。

Out of scope：

- 正式校務系統登入。
- SSO / RBAC。
- PostgreSQL 多人高併發部署。
- 自動判定物品所有權。
- 完全取代人工審核。

## 4. 技術方案

- 後端：Python、FastAPI。
- 資料庫：SQLite。
- 前端：FastAPI 回傳的單頁 HTML Demo。
- AI：預設 deterministic stub；設定 `LOST_FOUND_AI_BACKEND=yolov8n` 後可使用 Ultralytics YOLOv8n。
- 部署：本機 uvicorn 或 Docker。

## 5. 安全與資料治理

- 管理操作需 `LOST_FOUND_ADMIN_TOKEN`。
- Production 不允許使用預設 `demo-admin` token。
- `.env`、SQLite、uploads、artifacts、模型權重不應提交到公開 repo。
- 公開查詢只顯示 `公告中` 案件。
- 學生證、身分證、臉部等敏感線索會進人工覆核或校方處理。

## 6. 驗收方式

```powershell
pytest -q
pytest --cov=src --cov-fail-under=70 -q
```

手動 Demo：

1. 啟動 Web。
2. 上傳一張失物圖片。
3. 在管理端確認 AI 標籤與覆核狀態。
4. 覆核通過後，在公告搜尋查到該案件。
5. 重啟 server，確認案件仍存在。

## 7. 已知限制

- `yolov8n.pt` 是 COCO 基礎模型，不保證命中錢包、耳機、證件等校園常見失物。
- 未命中或低信心案件會進 `未分類 + 人工覆核`。
- SQLite 適合課程與競賽 Demo；正式多人系統建議改 PostgreSQL。
- Admin token 是最小保護，不等於正式登入系統。
