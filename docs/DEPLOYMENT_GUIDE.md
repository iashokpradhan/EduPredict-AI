# Deployment Guide

**Project:** EduPredict AI 2.0  
**Stack:** Python 3.11 · FastAPI · scikit-learn · SQLite / PostgreSQL  
**Repository:** https://github.com/iashokpradhan/EduPredict-AI

---

## 1. Local Development Setup

### Prerequisites

| Tool | Minimum Version |
|---|---|
| Python | 3.11+ |
| pip | 23+ |
| Git | 2.x |

### Step-by-Step Setup

```bash
# 1. Clone the repository
git clone https://github.com/iashokpradhan/EduPredict-AI
cd EduPredict-AI

# 2. Create and activate a virtual environment
python -m venv .venv

# Windows (PowerShell)
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Train ML models (~30 seconds)
python -m src.ml_v2

# 5. Start the development server
uvicorn src.api:app --reload --port 8000
```

The API will be available at: **http://localhost:8000**  
Interactive API docs (Swagger UI): **http://localhost:8000/docs**  
ReDoc documentation: **http://localhost:8000/redoc**

### Verify Installation

```bash
# Health check
curl http://localhost:8000/health
# Expected: {"status": "ok", "version": "2.0"}

# Run test suite
python -m unittest discover tests -v
# Expected: Ran 69 tests in ~9s — OK (skipped=1)
```

---

## 2. Environment Variables

Create a `.env` file in the project root (copy from `.env.example`):

```bash
cp .env.example .env
```

| Variable | Required | Default | Description |
|---|---|---|---|
| `SECRET_KEY` | **Yes (production)** | `dev-secret-key` | JWT signing secret. Use a long random string in production. |
| `DATABASE_URL` | No | SQLite (`./edupredict.db`) | PostgreSQL connection URL. If not set, SQLite is used automatically. |
| `GEMINI_API_KEY` | No | None | Google Gemini API key for LLM counselor. If not set, deterministic fallback is used. |
| `SMTP_HOST` | No | None | SMTP server hostname for email alerts (e.g., `smtp.gmail.com`) |
| `SMTP_PORT` | No | `587` | SMTP port (587 for TLS, 465 for SSL) |
| `SMTP_USER` | No | None | SMTP authentication username |
| `SMTP_PASSWORD` | No | None | SMTP authentication password |
| `ENVIRONMENT` | No | `development` | Set to `production` to disable debug output |
| `ALLOWED_ORIGINS` | No | `*` | Comma-separated CORS allowed origins |

### Generating a Secure SECRET_KEY

```bash
# Python
python -c "import secrets; print(secrets.token_hex(32))"

# PowerShell
[System.Convert]::ToBase64String((1..32 | ForEach-Object { Get-Random -Maximum 256 }))
```

---

## 3. Docker Deployment

### Dockerfile Overview

The `Dockerfile` uses a multi-stage approach:

1. **Stage 1 — Dependencies:** Install Python packages from `requirements.txt`
2. **Stage 2 — Model Build:** Run `python -m src.ml_v2` to train and serialize models
3. **Stage 3 — Runtime:** Start `uvicorn` server

### Build and Run

```dockerfile
# Build the image
docker build -t edupredict-ai .

# Run with environment variables
docker run -p 8000:8000 \
  -e SECRET_KEY=your-production-secret-key \
  -e DATABASE_URL=postgresql://user:password@host:5432/edupredict \
  -e GEMINI_API_KEY=your-gemini-key \
  edupredict-ai
```

### Docker Compose (with PostgreSQL)

```yaml
version: "3.9"
services:
  api:
    build: .
    ports:
      - "8000:8000"
    environment:
      - SECRET_KEY=${SECRET_KEY}
      - DATABASE_URL=postgresql://edupredict:password@db:5432/edupredict
      - GEMINI_API_KEY=${GEMINI_API_KEY}
    depends_on:
      - db

  db:
    image: postgres:15
    environment:
      POSTGRES_DB: edupredict
      POSTGRES_USER: edupredict
      POSTGRES_PASSWORD: password
    volumes:
      - pgdata:/var/lib/postgresql/data
      - ./sql/005_v2_schema_extensions.sql:/docker-entrypoint-initdb.d/005_v2.sql

volumes:
  pgdata:
```

```bash
docker compose up --build
```

---

## 4. Render Deployment (Cloud)

[Render](https://render.com) is the recommended cloud deployment platform for this project.

### Setup Steps

1. **Connect Repository:**
   - Go to [render.com](https://render.com) → New → Web Service
   - Connect your GitHub account and select `EduPredict-AI` repository

2. **Configure Service:**
   | Setting | Value |
   |---|---|
   | Environment | Python |
   | Build Command | `pip install -r requirements.txt && python -m src.ml_v2` |
   | Start Command | `uvicorn src.api:app --host 0.0.0.0 --port $PORT` |
   | Instance Type | Starter (512 MB RAM minimum) |

3. **Set Environment Variables** in the Render dashboard:
   - `SECRET_KEY` — generate a secure random string
   - `DATABASE_URL` — Render PostgreSQL connection string (add a Render PostgreSQL instance)
   - `GEMINI_API_KEY` — optional

4. **Auto-Deploy:**
   - Render automatically redeploys when you push to the `main` branch
   - Build logs are visible in the Render dashboard

5. **Health Check:**
   - Configure Render health check path: `GET /health`
   - Expected response: `{"status": "ok"}`
   - Render will restart the service if health check fails

### Render PostgreSQL

Add a PostgreSQL database from the Render dashboard:
- Copy the **Internal Database URL** as `DATABASE_URL` in your web service environment variables
- Run database migrations after first deploy (see Section 6)

---

## 5. GitHub Actions CI/CD

The CI pipeline is defined in `.github/workflows/ci.yml`.

### Pipeline Stages

```yaml
name: EduPredict AI CI

on:
  push:
    branches: [main]
  pull_request:
    branches: [main]

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4

      - name: Set up Python 3.11
        uses: actions/setup-python@v5
        with:
          python-version: "3.11"

      - name: Install dependencies
        run: pip install -r requirements.txt

      - name: Build synthetic demo models
        run: python -m src.ml_v2

      - name: Run test suite
        run: python -m unittest discover tests -v
```

### Pipeline Flow

```
Push to main
     │
     ▼
Install deps (pip install -r requirements.txt)
     │
     ▼
Build ML models (python -m src.ml_v2)
     │
     ▼
Run 69 tests (python -m unittest discover tests -v)
     │
     ▼
✅ Pass → Render auto-deploys
❌ Fail → Build blocked, notification sent
```

---

## 6. Database Migration

### SQLite (Development)

SQLite database is created automatically on first run. No migration step required.

### PostgreSQL (Production)

Run the V2 schema extension after first deployment:

```bash
# Via psql
psql $DATABASE_URL -f sql/005_v2_schema_extensions.sql

# Via Docker
docker exec -i <db_container> psql -U edupredict -d edupredict \
  < sql/005_v2_schema_extensions.sql
```

The migration script `sql/005_v2_schema_extensions.sql` adds:
- `checkpoints` table (CGPA velocity tracking)
- `interventions` table (intervention ticket lifecycle)
- `audit_log` table (admin action logging)
- Indexes for cohort query performance

### Migration Order

If setting up from scratch, apply migrations in order:

```bash
psql $DATABASE_URL -f sql/001_base_schema.sql
psql $DATABASE_URL -f sql/002_auth.sql
psql $DATABASE_URL -f sql/003_interventions.sql
psql $DATABASE_URL -f sql/004_cohort.sql
psql $DATABASE_URL -f sql/005_v2_schema_extensions.sql
```

---

## 7. Troubleshooting

| Problem | Likely Cause | Fix |
|---|---|---|
| `ModuleNotFoundError: src` | Not running from project root | `cd EduPredict-AI` then run commands |
| `Model files not found` | ML models not trained | Run `python -m src.ml_v2` |
| `401 Unauthorized` on all routes | `SECRET_KEY` mismatch | Ensure same `SECRET_KEY` used to sign and verify tokens |
| `sqlite3.OperationalError` | DB not initialized | Delete `edupredict.db` and restart; it will recreate |
| `GEMINI_API_KEY not set` | Optional; not an error | LLM counselor falls back to rule-based responses |
| Port 8000 already in use | Another process on 8000 | Use `--port 8001` or kill conflicting process |
