import hashlib
import hmac
import os
from fastapi import FastAPI, Header, HTTPException, Request
import requests

app = FastAPI(title="GitHub -> Prefect Webhook Receiver")

PREFECT_API_URL = os.getenv("PREFECT_API_URL", "http://127.0.0.1:4200/api")
WEBHOOK_SECRET = os.getenv("GITHUB_WEBHOOK_SECRET", "change-me-secret")
DEPLOYMENT_ID = os.getenv("PREFECT_DEPLOYMENT_ID", "")


def _verify_signature(payload: bytes, signature_header: str | None) -> bool:
    if not signature_header or not signature_header.startswith("sha256="):
        return False
    expected = "sha256=" + hmac.new(
        WEBHOOK_SECRET.encode("utf-8"), payload, hashlib.sha256
    ).hexdigest()
    return hmac.compare_digest(expected, signature_header)


@app.post("/webhook/github")
async def github_webhook(
    request: Request,
    x_hub_signature_256: str | None = Header(default=None),
    x_github_event: str | None = Header(default=None),
):
    body = await request.body()
    if not _verify_signature(body, x_hub_signature_256):
        raise HTTPException(status_code=401, detail="Invalid webhook signature")

    if x_github_event != "push":
        return {"status": "ignored", "event": x_github_event}

    if not DEPLOYMENT_ID:
        raise HTTPException(status_code=500, detail="PREFECT_DEPLOYMENT_ID not set")

    resp = requests.post(
        f"{PREFECT_API_URL}/deployments/{DEPLOYMENT_ID}/create_flow_run",
        json={"parameters": {}},
        timeout=10,
    )
    resp.raise_for_status()
    return {"status": "triggered", "flow_run": resp.json()}
