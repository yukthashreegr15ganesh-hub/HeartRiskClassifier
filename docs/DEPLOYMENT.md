# Local Development & Deployment Guide

> Note: This project is configured for local educational execution and QA verification. Do not deploy as a clinical service.

## 1. Prerequisites
- Python 3.10+
- Node.js 20+ and npm

## 2. Environment Setup
1. Install Python dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Copy and review backend environment variables (`backend/.env.example` -> `backend/.env`):
   ```env
   APP_NAME=HeartRiskClassifier API
   APP_VERSION=1.0.0
   ENVIRONMENT=development
   CORS_ORIGINS=http://localhost:5173,http://127.0.0.1:5173,http://localhost:4173
   MODEL_DIR=models
   DATA_DIR=data/processed
   LOG_LEVEL=INFO
   ```

## 3. Data Pipeline & Model Training
```bash
python scripts/download_data.py
python scripts/preprocess_eda.py
python scripts/train_models.py
```

## 4. Running Locally
### Backend (FastAPI + Uvicorn)
```bash
cd backend
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```
API docs available at `http://127.0.0.1:8000/docs`.

### Frontend (React + Vite)
```bash
cd frontend
npm install
npm run dev
```
Frontend available at `http://localhost:5173` (with Vite dev proxy forwarding `/api`, `/health`, and `/model-info` to `http://127.0.0.1:8000`).

## 5. Production Build Check
```bash
cd frontend
npm run typecheck
npm run test
npm run build
```

## 6. Cloud Deployment Notes (When Ready Later)
- Set `CORS_ORIGINS` strictly to your deployed frontend origin(s).
- Set `VITE_API_BASE_URL` at frontend build time if serving frontend and backend from separate origins.
- Ensure `models/` and `data/processed/eda_summary.json` are mounted or packaged alongside `backend/`.
- Run uvicorn with `--no-access-log` or reverse-proxy logging policies that do not capture request bodies on `/api/predict`.
