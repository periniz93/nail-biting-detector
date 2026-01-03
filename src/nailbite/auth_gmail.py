"""OAuth helper for Gmail API."""

from __future__ import annotations

import argparse
import json
import os

from nailbite.gmail_api import get_gmail_service


def main() -> int:
    parser = argparse.ArgumentParser(description="Authorize Gmail API for nailbite")
    parser.add_argument("--config", default="config/default.json")
    args = parser.parse_args()

    if not os.path.exists(args.config):
        raise FileNotFoundError(f"Config not found: {args.config}")

    with open(args.config, "r", encoding="utf-8") as f:
        config = json.load(f)

    email_cfg = config["stimulus"]["email"]
    credentials_file = email_cfg.get("credentials_file", "")
    token_file = email_cfg.get("token_file", "")

    service, error = get_gmail_service(credentials_file, token_file, interactive=True)
    if error:
        print(f"Auth failed: {error}")
        return 1

    if service:
        print(f"Gmail API authorized. Token stored at {token_file}")
        return 0

    print("Auth failed: unknown error")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
