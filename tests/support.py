"""Shared helpers for API tests."""

from __future__ import annotations

from typing import Any


def login_headers(client: Any, email: str, password: str) -> dict[str, str]:
    """Sign in through the real endpoint and return an Authorization header."""
    response = client.post("/api/v1/auth/login", json={"email": email, "password": password})
    assert response.status_code == 200, response.text
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


def advisor_headers(client: Any) -> dict[str, str]:
    return login_headers(client, "dr.mehta@iilm.edu", "advisor123")


def student_headers(client: Any) -> dict[str, str]:
    return login_headers(client, "aarav.sharma@iilm.edu", "student123")
