"""Security regression tests: privilege escalation, token forgery, throttling, hashing."""

from __future__ import annotations

import hashlib
import os
import tempfile
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from src import api, db
from src.auth import (
    LoginThrottle, create_access_token, decode_access_token, hash_password,
    needs_rehash, verify_password,
)
from fastapi import HTTPException


class AuthSecurityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        db.initialize_core_database()
        cls.client = TestClient(api.app)

    def _email(self) -> str:
        return f"user.{uuid.uuid4().hex[:8]}@iilm.edu"

    def test_cannot_self_register_as_advisor(self):
        res = self.client.post("/api/v1/auth/register", json={
            "email": self._email(), "password": "a-long-password", "full_name": "Eve", "role": "advisor"})
        self.assertEqual(res.status_code, 403)

    def test_registered_user_is_student_and_cannot_claim_student_record(self):
        res = self.client.post("/api/v1/auth/register", json={
            "email": self._email(), "password": "a-long-password", "full_name": "Eve", "student_id": "S00001"})
        self.assertEqual(res.status_code, 200)
        user = res.json()["user"]
        self.assertEqual(user["role"], "student")
        self.assertIsNone(user["student_id"])
        token = decode_access_token(res.json()["access_token"])
        self.assertEqual(token["role"], "student")

    def test_advisor_allowlist_grants_role_server_side(self):
        email = self._email()
        with patch.dict(os.environ, {"EDUPREDICT_ADVISOR_EMAILS": email}):
            res = self.client.post("/api/v1/auth/register", json={
                "email": email, "password": "a-long-password", "full_name": "Prof"})
        self.assertEqual(res.json()["user"]["role"], "advisor")

    def test_registration_rejects_foreign_domain_and_weak_passwords(self):
        self.assertEqual(self.client.post("/api/v1/auth/register", json={
            "email": "x@gmail.com", "password": "a-long-password", "full_name": "X"}).status_code, 400)
        self.assertEqual(self.client.post("/api/v1/auth/register", json={
            "email": self._email(), "password": "short", "full_name": "X"}).status_code, 400)

    def test_google_login_cannot_be_bypassed_with_a_fake_token(self):
        # Previously any string was accepted as an id_token for any @iilm.edu email.
        with patch.dict(os.environ, {"EDUPREDICT_FIREBASE_API_KEY": ""}):
            res = self.client.post("/api/v1/auth/firebase-login", json={
                "id_token": "x" * 40, "email": "dr.mehta@iilm.edu"})
        self.assertEqual(res.status_code, 503)

    def test_google_login_uses_verified_email_not_client_claim(self):
        verified = {"email": "legit.student@iilm.edu", "emailVerified": True, "displayName": "Legit"}
        with patch.object(api, "_verify_firebase_token", return_value=verified):
            res = self.client.post("/api/v1/auth/firebase-login", json={
                "id_token": "x" * 40, "email": "dr.mehta@iilm.edu", "full_name": "Fake"})
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["user"]["email"], "legit.student@iilm.edu")
        self.assertEqual(res.json()["user"]["role"], "student")

    def test_google_login_rejects_non_institutional_verified_email(self):
        verified = {"email": "someone@gmail.com", "emailVerified": True}
        with patch.object(api, "_verify_firebase_token", return_value=verified):
            res = self.client.post("/api/v1/auth/firebase-login", json={"id_token": "x" * 40})
        self.assertEqual(res.status_code, 400)

    def test_tampered_and_forged_tokens_are_rejected(self):
        token = create_access_token(5, "a@iilm.edu", "student", "A")
        head, body, sig = token.split(".")
        forged = ".".join([head, body.replace(body[:4], "AAAA", 1), sig])
        for bad in (forged, token[:-3] + "xyz", "not.a.token", "x"):
            res = self.client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {bad}"})
            self.assertEqual(res.status_code, 401, bad)

    def test_no_hardcoded_default_secret(self):
        from src import auth
        self.assertNotIn("capstone-jwt-secret", auth.AUTH_SECRET_KEY)
        self.assertGreaterEqual(len(auth.AUTH_SECRET_KEY), 32)

    def test_login_throttle_blocks_after_repeated_failures(self):
        email = self._email()
        for _ in range(5):
            self.assertEqual(self.client.post("/api/v1/auth/login",
                                              json={"email": email, "password": "nope-nope"}).status_code, 401)
        res = self.client.post("/api/v1/auth/login", json={"email": email, "password": "nope-nope"})
        self.assertEqual(res.status_code, 429)
        self.assertIn("Retry-After", res.headers)

    def test_security_headers_present_and_cors_closed_by_default(self):
        res = self.client.get("/api/v1/health", headers={"Origin": "https://evil.example"})
        self.assertEqual(res.headers["X-Content-Type-Options"], "nosniff")
        self.assertEqual(res.headers["X-Frame-Options"], "DENY")
        self.assertNotIn("access-control-allow-origin", {k.lower() for k in res.headers})


class PasswordHashingTests(unittest.TestCase):
    def test_new_hashes_use_600k_iterations_and_unique_salts(self):
        a, b = hash_password("correct horse"), hash_password("correct horse")
        self.assertTrue(a.startswith("pbkdf2$600000$"))
        self.assertNotEqual(a, b)
        self.assertFalse(needs_rehash(a))

    def test_legacy_hashes_still_verify_and_are_flagged_for_upgrade(self):
        salt = "abc123"
        legacy = f"{salt}${hashlib.pbkdf2_hmac('sha256', b'oldpass', salt.encode(), 100_000).hex()}"
        self.assertTrue(verify_password("oldpass", legacy))
        self.assertFalse(verify_password("bad", legacy))
        self.assertTrue(needs_rehash(legacy))

    def test_malformed_hash_never_verifies(self):
        for bad in ("", "garbage", "pbkdf2$x$y$z", "$$"):
            self.assertFalse(verify_password("anything", bad))


class ThrottleUnitTests(unittest.TestCase):
    def test_window_expiry_and_reset(self):
        t = LoginThrottle(limit=2, window=300)
        t.record_failure("k"); t.record_failure("k")
        with self.assertRaises(HTTPException) as ctx:
            t.check("k")
        self.assertEqual(ctx.exception.status_code, 429)
        t.reset("k")
        t.check("k")  # no longer blocked


if __name__ == "__main__":
    unittest.main()
