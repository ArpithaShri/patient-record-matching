"""Reusable HTTP client for the PatientGraph AI FastAPI backend."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import requests


class APIError(RuntimeError):
    """Structured error raised when backend communication fails or returns non-2xx."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


@dataclass(frozen=True)
class PatientGraphAPIClient:
    """Thin, defensive REST client targeting the FastAPI backend endpoints."""

    base_url: str = "http://127.0.0.1:8000"
    timeout_seconds: float = 20.0

    def _url(self, path: str) -> str:
        clean_base = self.base_url.strip().rstrip("/")
        clean_path = path if path.startswith("/") else f"/{path}"
        return f"{clean_base}{clean_path}"

    def _request(
        self,
        method: str,
        path: str,
        *,
        json_body: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
        api_key: str | None = None,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        headers: dict[str, str] = {"Accept": "application/json"}
        if api_key is not None and api_key.strip():
            headers["X-Review-API-Key"] = api_key.strip()

        try:
            response = requests.request(
                method=method,
                url=self._url(path),
                json=json_body,
                params=params,
                headers=headers,
                timeout=timeout if timeout is not None else self.timeout_seconds,
            )
        except requests.Timeout as exc:
            raise APIError(
                f"Request to {path} timed out after {timeout or self.timeout_seconds:.0f}s."
            ) from exc
        except requests.ConnectionError as exc:
            raise APIError(
                f"Cannot connect to PatientGraph AI backend at {self.base_url}."
            ) from exc
        except requests.RequestException as exc:
            raise APIError(f"HTTP client failure calling {path}: {exc}") from exc

        try:
            payload = response.json()
        except ValueError as exc:
            raise APIError(
                f"Backend returned invalid JSON (HTTP {response.status_code}) from {path}.",
                status_code=response.status_code,
            ) from exc

        if not response.ok:
            detail = (
                payload.get("detail")
                if isinstance(payload, dict) and payload.get("detail") is not None
                else response.reason or "Request failed"
            )
            if isinstance(detail, list):
                # Format Pydantic 422 validation errors cleanly for UI display.
                parts = []
                for err in detail:
                    if isinstance(err, dict):
                        loc = ".".join(str(p) for p in err.get("loc", []))
                        msg = str(err.get("msg", "Invalid field"))
                        parts.append(f"{loc}: {msg}" if loc else msg)
                    else:
                        parts.append(str(err))
                detail_text = "; ".join(parts)
            else:
                detail_text = str(detail)
            raise APIError(
                f"HTTP {response.status_code}: {detail_text}",
                status_code=response.status_code,
            )

        if not isinstance(payload, dict):
            raise APIError(
                f"Unexpected response shape from {path}: expected JSON object.",
                status_code=response.status_code,
            )
        return payload

    def get_health(self) -> dict[str, Any]:
        return self._request("GET", "/health", timeout=5.0)

    def get_version(self) -> dict[str, Any]:
        return self._request("GET", "/version", timeout=5.0)

    def get_evaluation_summary(self) -> dict[str, Any]:
        return self._request("GET", "/evaluation/summary", timeout=10.0)

    def match_patient(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._request("POST", "/match", json_body=payload, timeout=30.0)

    def link_batch(
        self,
        records: list[dict[str, Any]],
        *,
        batch_id: str | None = None,
        run_id: str | None = None,
        enqueue_reviews: bool = True,
        persist: bool = True,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "records": records,
            "enqueue_reviews": enqueue_reviews,
            "persist": persist,
        }
        if batch_id and batch_id.strip():
            body["batch_id"] = batch_id.strip()
        if run_id and run_id.strip():
            body["run_id"] = run_id.strip()
        return self._request("POST", "/link-batch", json_body=body, timeout=30.0)

    def list_review_queue(
        self,
        api_key: str,
        *,
        status: str | None = None,
        limit: int = 20,
        offset: int = 0,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {"limit": limit, "offset": offset}
        if status and status != "all":
            params["status"] = status
        return self._request("GET", "/review-queue", params=params, api_key=api_key)

    def get_review_detail(self, api_key: str, review_id: str) -> dict[str, Any]:
        return self._request("GET", f"/review-queue/{review_id}", api_key=api_key)

    def submit_review_decision(
        self,
        api_key: str,
        review_id: str,
        *,
        decision: str,
        decision_reason: str,
        target_entity_id: str | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "decision": decision,
            "decision_reason": decision_reason,
        }
        if target_entity_id and target_entity_id.strip():
            body["target_entity_id"] = target_entity_id.strip()
        return self._request(
            "POST",
            f"/review-queue/{review_id}/decision",
            json_body=body,
            api_key=api_key,
        )

    def reconcile_reviews(
        self,
        api_key: str,
        *,
        review_ids: list[str] | None = None,
        run_id: str | None = None,
        persist: bool = True,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {"persist": persist}
        if review_ids:
            body["review_ids"] = review_ids
        if run_id and run_id.strip():
            body["run_id"] = run_id.strip()
        return self._request(
            "POST",
            "/reviews/reconcile",
            json_body=body,
            api_key=api_key,
            timeout=30.0,
        )

    def list_entities(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
        run_id: str | None = None,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {"limit": limit, "offset": offset}
        if run_id and run_id.strip():
            params["run_id"] = run_id.strip()
        return self._request("GET", "/entities", params=params)

    def get_entity_detail(
        self,
        entity_id: str,
        *,
        run_id: str | None = None,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {}
        if run_id and run_id.strip():
            params["run_id"] = run_id.strip()
        return self._request("GET", f"/entities/{entity_id}", params=params or None)
