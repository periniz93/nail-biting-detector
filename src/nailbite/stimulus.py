"""Stimulus module with pluggable sinks and rate limits."""

from __future__ import annotations

import base64
import time
from email.message import EmailMessage
from typing import Optional

from nailbite.gmail_api import get_gmail_service

class Stimulus:
    def __init__(self, sound_cfg: dict, notify_cfg: dict, email_cfg: dict):
        self.sound_cfg = sound_cfg
        self.notify_cfg = notify_cfg
        self.email_cfg = email_cfg
        self._last_email_ts = 0.0

    def on_episode_start(self, thumbnail_path: Optional[str]) -> Optional[str]:
        # TODO: play sound and/or desktop notification
        if self.email_cfg.get("enabled"):
            return self._send_email(thumbnail_path)
        return None

    def _send_email(self, thumbnail_path: Optional[str]) -> Optional[str]:
        now = time.time()
        cooldown = float(self.email_cfg.get("cooldown_seconds", 600))
        if now - self._last_email_ts < cooldown:
            return "email_rate_limited"

        provider = self.email_cfg.get("provider", "gmail_api")
        from_addr = self.email_cfg.get("from_addr", "")
        to_addr = self.email_cfg.get("to_addr", "")
        subject_prefix = self.email_cfg.get("subject_prefix", "[nailbite]")

        if not from_addr or not to_addr:
            return "email_missing_config"

        msg = EmailMessage()
        msg["From"] = from_addr
        msg["To"] = to_addr
        msg["Subject"] = f"{subject_prefix} nail-biting detected"
        body_text = self.email_cfg.get("body_text", "Nail-biting detected. See attached thumbnail if available.")
        msg.set_content(body_text)

        if thumbnail_path and self.email_cfg.get("send_thumbnail", True):
            try:
                with open(thumbnail_path, "rb") as f:
                    img_data = f.read()
                msg.add_attachment(img_data, maintype="image", subtype="jpeg", filename="event.jpg")
            except OSError:
                pass

        if provider == "gmail_api":
            credentials_file = self.email_cfg.get("credentials_file", "")
            token_file = self.email_cfg.get("token_file", "")
            service, error = get_gmail_service(credentials_file, token_file, interactive=False)
            if error:
                return error

            raw = base64.urlsafe_b64encode(msg.as_bytes()).decode("utf-8")
            response = service.users().messages().send(userId="me", body={"raw": raw}).execute()
            return f"email_sent:{response.get('id', 'unknown')}"
        else:
            return "email_provider_unsupported"

        self._last_email_ts = now
        return "email_sent"
