"""Notifications for trip events.

Every event lands in the notifications table (the in-app inbox the API and
Streamlit read). If OPS_WEBHOOK_URL is set, the same event is POSTed there
as JSON, which covers Slack/Discord-style incoming webhooks and anything
that can receive one. A failing webhook is logged, never raised: a dead
notification channel must not stop the monitor.
"""

import os
from typing import Optional

import requests

from logger.logging import get_logger
from models.trip_ops import Notification
from monitoring import store
from utils.api_retry import DEFAULT_TIMEOUT

logger = get_logger(__name__)


class Notifier:
    def __init__(self, webhook_url: Optional[str] = None):
        self.webhook_url = webhook_url if webhook_url is not None else os.getenv("OPS_WEBHOOK_URL") or None

    def notify(self, event: str, message: str, trip_id: Optional[str] = None, payload: Optional[dict] = None) -> Notification:
        notification = store.add_notification(event, message, trip_id=trip_id, payload=payload)
        logger.info("[ops:%s] %s", event, message)

        if self.webhook_url:
            body = {
                "event": event,
                "text": message,  # Slack/Discord-compatible field
                "trip_id": trip_id,
                "payload": payload or {},
                "created_at": notification.created_at,
            }
            try:
                requests.post(self.webhook_url, json=body, timeout=DEFAULT_TIMEOUT).raise_for_status()
            except requests.exceptions.RequestException as e:
                logger.warning("Webhook delivery failed for %s: %s", event, e)
        return notification
