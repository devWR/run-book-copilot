import hmac
import threading
from collections.abc import Mapping

from fastapi import APIRouter, Depends, Header, HTTPException
from pydantic import BaseModel


class UnknownFault(ValueError):
    pass


class AdminTokenMissing(RuntimeError):
    pass


class FaultSwitch:
    """Process-local on/off state. It is lost on restart on purpose: a restart clears a fault."""

    def __init__(self, allowed: frozenset[str]) -> None:
        self._allowed = allowed
        self._active: str | None = None
        self._lock = threading.Lock()

    @property
    def active(self) -> str | None:
        return self._active

    def is_active(self, name: str) -> bool:
        return self._active == name

    def set(self, name: str | None) -> None:
        if name is not None and name not in self._allowed:
            raise UnknownFault(name)
        with self._lock:
            self._active = name


class FaultRequest(BaseModel):
    # No default: a body without "name" is a client mistake, not a request to clear.
    name: str | None


def read_admin_token(env: Mapping[str, str]) -> str:
    token = env.get("FAULT_ADMIN_TOKEN", "").strip()
    if not token:
        raise AdminTokenMissing("FAULT_ADMIN_TOKEN must be set")
    return token


def build_admin_router(switch: FaultSwitch, token: str) -> APIRouter:
    if not token:
        raise AdminTokenMissing("the admin token must not be empty")

    def require_token(authorization: str | None = Header(default=None)) -> None:
        expected = f"Bearer {token}"
        # Constant-time compare, so response timing does not leak the token.
        if authorization is None or not hmac.compare_digest(
            authorization.encode(), expected.encode()
        ):
            raise HTTPException(status_code=401, detail="invalid or missing token")

    router = APIRouter(prefix="/admin", dependencies=[Depends(require_token)])

    @router.post("/fault")
    def set_fault(body: FaultRequest) -> dict[str, str | None]:
        try:
            switch.set(body.name)
        except UnknownFault:
            raise HTTPException(status_code=422, detail="unknown fault for this service") from None
        return {"name": switch.active}

    @router.get("/fault")
    def get_fault() -> dict[str, str | None]:
        return {"name": switch.active}

    return router
