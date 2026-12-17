"""Single-password auth: argon2 hash, signed session cookie, bearer token for the bot.

Tailscale authenticates the *device*; this authenticates the *person*, so a
lost unlocked phone isn't a fully authenticated vault.
"""

from __future__ import annotations

import hmac
import threading
import time
from collections import defaultdict, deque

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError
from itsdangerous import BadSignature, URLSafeTimedSerializer

COOKIE = "brain_session"
_hasher = PasswordHasher()


def hash_password(password: str) -> str:
    return _hasher.hash(password)


def verify_password(password_hash: str, password: str) -> bool:
    try:
        return _hasher.verify(password_hash, password)
    except (VerifyMismatchError, VerificationError, InvalidHashError):
        return False


class Sessions:
    """Stateless signed cookies. Rotating BRAIN_SECRET_KEY logs everyone out."""

    def __init__(self, secret_key: str, max_age_days: int = 30):
        self._s = URLSafeTimedSerializer(secret_key, salt="brain-core.session")
        self.max_age = max_age_days * 86400

    def issue(self) -> str:
        return self._s.dumps({"u": "owner"})

    def valid(self, cookie: str | None) -> bool:
        if not cookie:
            return False
        try:
            data = self._s.loads(cookie, max_age=self.max_age)
        except BadSignature:                       # includes SignatureExpired
            return False
        return isinstance(data, dict) and data.get("u") == "owner"


def bearer_ok(header: str | None, token: str) -> bool:
    """`Authorization: Bearer <token>` — constant-time compare."""
    if not header or not token:
        return False
    scheme, _, value = header.partition(" ")
    if scheme.lower() != "bearer" or not value:
        return False
    return hmac.compare_digest(value.strip().encode(), token.encode())


class RateLimiter:
    """Sliding window: at most `limit` attempts per `window` seconds per key."""

    def __init__(self, limit: int = 5, window: float = 60.0):
        self.limit, self.window = limit, window
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key: str, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now
        with self._lock:
            hits = self._hits[key]
            while hits and now - hits[0] >= self.window:
                hits.popleft()
            if len(hits) >= self.limit:
                return False
            hits.append(now)
            if len(self._hits) > 10_000:           # don't grow without bound
                for k in [k for k, v in self._hits.items() if not v]:
                    del self._hits[k]
            return True

    def retry_after(self, key: str, now: float | None = None) -> int:
        now = time.monotonic() if now is None else now
        with self._lock:
            hits = self._hits.get(key)
            if not hits:
                return 0
            return max(1, int(self.window - (now - hits[0])) + 1)
