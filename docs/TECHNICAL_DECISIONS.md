# Technical Decisions Record (`TECHNICAL_DECISIONS.md`)

1. **Dual-Database Strategy (SQLite + PostgreSQL):**
   - Retain `src/db.py` dual-engine pattern so local development, CI, and offline viva demos work with zero setup via `data/edupredict.db`, while production Render/PostgreSQL uses `EDUPREDICT_DATABASE_URL`.
2. **Test Runner Compatibility (`unittest` + `pytest` compatible):**
   - Existing CI (`.github/workflows/ci.yml`) and `.venv` use `unittest` (`python -m unittest discover tests -v`). All new tests will inherit `unittest.TestCase` / `IsolatedAsyncioTestCase` so they run seamlessly under both `unittest` and `pytest`.
3. **Lightweight Production Dependencies (`fpdf2` over heavy native PDF libs):**
   - Use pure-Python `fpdf2` for server-side PDF dossier generation (zero C/Cairo system dependency issues on Windows or Render Docker containers).
   - Keep `scipy` (already in `requirements.txt`) for constrained counterfactual optimization (`scipy.optimize.minimize`) and statistical calibration.
4. **LLM Counselor Architecture (Gemini REST via `httpx` + Deterministic Fallback):**
   - Rather than adding heavy SDKs or exposing keys in frontend JS, call Gemini API (when `GEMINI_API_KEY` env var is set) via `httpx` on the backend with strict ML-context grounding, and automatically fall back to a structured, context-aware deterministic counselor when no API key is configured.
5. **Security Rule Enforcement:**
   - Never use `innerHTML` in `frontend/index.html` (enforced by `test_missing_models_do_not_block_core_routes_or_frontend`). Use `DOMParser` or safe `textContent`/DOM node creation exclusively.
   - Never leak `Student_ID` or `Final_CGPA` into model feature matrices.
