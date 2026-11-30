"""Authentication, Role-Based Access Control (RBAC), and Session Security.

Provides:
- PBKDF2-HMAC-SHA256 password hashing with unique random salts.
- Cryptographically signed JSON Web Token (JWT) creation and verification using
  HMAC-SHA256 (standard library implementation, zero external dependency).
- Role-based authorization dependencies for FastAPI endpoints (Student vs. Advisor).
- Institutional email domain enforcement: only @iilm.edu addresses are accepted.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import os
import secrets
import time
from collections import defaultdict, deque
from typing import Any

from fastapi import HTTPException, Security
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from src import db


LOGGER = logging.getLogger("edupredict.auth")


def _load_secret() -> str:
    """Signing key from the environment; a random per-process key otherwise.

    There is deliberately no hard-coded fallback: a published default secret lets
    anyone forge advisor tokens. A random key only invalidates sessions on restart.
    """
    secret = os.environ.get("EDUPREDICT_AUTH_SECRET", "").strip()
    if len(secret) >= 32:
        return secret
    if secret:
        LOGGER.warning("EDUPREDICT_AUTH_SECRET is shorter than 32 characters; using a random key instead.")
    else:
        LOGGER.warning("EDUPREDICT_AUTH_SECRET is not set; using a random per-process signing key "
                       "(sessions reset on restart). Set a 32+ character secret in production.")
    return secrets.token_urlsafe(48)


AUTH_SECRET_KEY = _load_secret()
JWT_ALGORITHM = "HS256"
JWT_EXPIRATION_SECONDS = 3600 * 8  # 8 hours
MIN_PASSWORD_LENGTH = 8

# ── Institutional Email Policy ────────────────────────────────────────────────
ALLOWED_EMAIL_DOMAIN = os.environ.get("IILM_EMAIL_DOMAIN", "iilm.edu")
# Demo accounts that bypass domain enforcement (internal use only)
_DEMO_EMAILS = {"aarav.sharma@iilm.edu", "dr.mehta@iilm.edu"}

security_bearer = HTTPBearer(auto_error=False)


def validate_iilm_email(email: str) -> None:
    """Raise HTTP 400 if the email address is not from the allowed institutional domain."""
    email = email.strip().lower()
    if not email.endswith(f"@{ALLOWED_EMAIL_DOMAIN}"):
        raise HTTPException(
            status_code=400,
            detail=(
                f"Only institutional @{ALLOWED_EMAIL_DOMAIN} email addresses are accepted. "
                "Please use your IILM University email to register."
            ),
        )


PBKDF2_ITERATIONS = 600_000  # OWASP 2023 guidance for PBKDF2-HMAC-SHA256
_LEGACY_ITERATIONS = 100_000


def hash_password(password: str, salt: str | None = None, iterations: int = PBKDF2_ITERATIONS) -> str:
    """PBKDF2-HMAC-SHA256 hash, stored as ``pbkdf2$<iterations>$<salt>$<hash>``."""
    salt = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), iterations).hex()
    return f"pbkdf2${iterations}${salt}${digest}"


def verify_password(plain_password: str, stored_hash: str) -> bool:
    """Verify against the current format or the legacy ``salt$hash`` (100k iterations) format."""
    try:
        if stored_hash.startswith("pbkdf2$"):
            _, iterations, salt, expected = stored_hash.split("$", 3)
            rounds = int(iterations)
        else:
            salt, expected = stored_hash.split("$", 1)
            rounds = _LEGACY_ITERATIONS
        actual = hashlib.pbkdf2_hmac("sha256", plain_password.encode("utf-8"), salt.encode("utf-8"), rounds).hex()
        return hmac.compare_digest(actual, expected)
    except Exception:
        return False


def needs_rehash(stored_hash: str) -> bool:
    return not stored_hash.startswith(f"pbkdf2${PBKDF2_ITERATIONS}$")


def validate_password_strength(password: str) -> None:
    if len(password) < MIN_PASSWORD_LENGTH:
        raise HTTPException(status_code=400, detail=f"Password must be at least {MIN_PASSWORD_LENGTH} characters long.")
    if password.lower() in {"password", "12345678", "iilm1234", "student123", "advisor123"}:
        raise HTTPException(status_code=400, detail="Password is too common; choose a different one.")


# ── Login throttling (in-memory, per process) ────────────────────────────────
class LoginThrottle:
    """Block repeated failed logins: ``limit`` failures per ``window`` seconds per key."""

    def __init__(self, limit: int = 5, window: int = 300) -> None:
        self.limit, self.window = limit, window
        self._failures: dict[str, deque[float]] = defaultdict(deque)

    def _prune(self, key: str, now: float) -> deque[float]:
        q = self._failures[key]
        while q and now - q[0] > self.window:
            q.popleft()
        return q

    def check(self, key: str) -> None:
        q = self._prune(key, time.monotonic())
        if len(q) >= self.limit:
            retry = int(self.window - (time.monotonic() - q[0])) + 1
            raise HTTPException(status_code=429, detail=f"Too many failed sign-in attempts. Try again in {retry}s.",
                                headers={"Retry-After": str(retry)})

    def record_failure(self, key: str) -> None:
        self._prune(key, time.monotonic()).append(time.monotonic())

    def reset(self, key: str) -> None:
        self._failures.pop(key, None)


login_throttle = LoginThrottle()


def advisor_allowlist() -> set[str]:
    """Emails granted the advisor role, from EDUPREDICT_ADVISOR_EMAILS (comma separated)."""
    raw = os.environ.get("EDUPREDICT_ADVISOR_EMAILS", "")
    return {e.strip().lower() for e in raw.split(",") if e.strip()}


def _base64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode("utf-8").rstrip("=")


def _base64url_decode(s: str) -> bytes:
    padding = "=" * ((4 - len(s) % 4) % 4)
    return base64.urlsafe_b64decode(s + padding)


def create_access_token(user_id: int, email: str, role: str, full_name: str) -> str:
    """Generate a standard HS256-signed JWT token."""
    header = {"alg": JWT_ALGORITHM, "typ": "JWT"}
    now = int(time.time())
    payload = {
        "sub": str(user_id),
        "email": email,
        "role": role,
        "name": full_name,
        "iat": now,
        "exp": now + JWT_EXPIRATION_SECONDS,
    }

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    payload_bytes = json.dumps(payload, separators=(",", ":")).encode("utf-8")

    unsigned_token = f"{_base64url_encode(header_bytes)}.{_base64url_encode(payload_bytes)}"
    signature = hmac.new(
        AUTH_SECRET_KEY.encode("utf-8"),
        unsigned_token.encode("utf-8"),
        hashlib.sha256,
    ).digest()

    return f"{unsigned_token}.{_base64url_encode(signature)}"


def decode_access_token(token: str) -> dict[str, Any]:
    """Validate and decode HS256-signed JWT token."""
    parts = token.split(".")
    if len(parts) != 3:
        raise HTTPException(status_code=401, detail="Malformed authorization token.")

    unsigned_token = f"{parts[0]}.{parts[1]}"
    expected_sig = hmac.new(
        AUTH_SECRET_KEY.encode("utf-8"),
        unsigned_token.encode("utf-8"),
        hashlib.sha256,
    ).digest()

    try:
        actual_sig = _base64url_decode(parts[2])
    except Exception:
        raise HTTPException(status_code=401, detail="Malformed authorization token.")
    if not hmac.compare_digest(expected_sig, actual_sig):
        raise HTTPException(status_code=401, detail="Invalid token signature.")

    try:
        payload = json.loads(_base64url_decode(parts[1]).decode("utf-8"))
    except Exception:
        raise HTTPException(status_code=401, detail="Invalid token payload encoding.")

    if payload.get("exp", 0) < int(time.time()):
        raise HTTPException(status_code=401, detail="Token expired. Please sign in again.")

    return payload


async def get_current_user_optional(
    auth: HTTPAuthorizationCredentials | None = Security(security_bearer),
) -> dict[str, Any] | None:
    """Return user info if token is present, else None (safe for public endpoints)."""
    if not auth or not auth.credentials:
        return None
    try:
        return decode_access_token(auth.credentials)
    except HTTPException:
        return None


async def require_authenticated_user(
    auth: HTTPAuthorizationCredentials | None = Security(security_bearer),
) -> dict[str, Any]:
    """Enforce valid JWT token on protected routes."""
    if not auth or not auth.credentials:
        raise HTTPException(status_code=401, detail="Authentication required. Please sign in.")
    return decode_access_token(auth.credentials)


async def require_advisor_role(
    auth: HTTPAuthorizationCredentials | None = Security(security_bearer),
) -> dict[str, Any]:
    """Enforce Advisor/Faculty authorization on institutional routes."""
    user = await require_authenticated_user(auth)
    if user.get("role") not in {"advisor", "admin"}:
        raise HTTPException(
            status_code=403,
            detail="Faculty Advisor role required to access this resource.",
        )
    return user
