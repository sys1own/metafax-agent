"""One error type for the service layer: an HTTP-like status, a stable code and a plain sentence."""

from __future__ import annotations


class ServiceError(Exception):
    def __init__(self, status: int, code: str, detail: str, hint: str = "") -> None:
        super().__init__(f"{code}: {detail}")
        self.status, self.code, self.detail, self.hint = status, code, detail, hint


def not_found(what: str) -> ServiceError:
    return ServiceError(404, "NOT_FOUND", f"{what} was not found")
