# Nail-biting detector

Always-on, CPU-only webcam pipeline for detecting hand-to-mouth contact and triggering a stimulus (sound/notification). This repo starts with a lightweight, rule-based detector so we can iterate quickly and collect logs for a future classifier.

## Goals (v1)

- Run for 4+ hours without increasing latency or memory usage.
- Detect hand/finger contact with the mouth region and trigger a stimulus.
- Log clean episodes with timestamps and basic stats for later tuning.

## Non-goals (v1)

- Deep video models or GPU inference.
- Perfect precision/recall on day one.

## Architecture (modules)

1) Capture: keep only the latest frame to avoid latency creep.
2) Inference: CPU hand landmarks + face mesh (mouth tracking).
3) Features: fingertip-to-mouth distance + inside-mouth checks.
4) Episode state machine: debounce and hysteresis.
5) Stimulus: Gmail API email/MMS + (later sound/desktop notify/bulb).
6) Logging: jsonl episodes + optional thumbnails.

## Project layout

- `src/nailbite/` core code.
- `config/` runtime configuration.
- `docs/` design notes.

## Quick start (dev)

1) Install system tools:

```bash
sudo apt-get update
sudo apt-get install -y v4l-utils ffmpeg
```

2) Create a Python 3.11 environment and install deps (to be finalized):

```bash
python3.11 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
```

3) Run in development mode:

```bash
PYTHONPATH=src python -m nailbite.main --config config/default.json
```

To view the overlay preview while tuning:

```bash
./scripts/run_preview.sh
```

To run headless in the background (PID printed):

```bash
./scripts/run_headless.sh
```

## Notes

- Webcam device is typically `/dev/video0`.
- Start at 640x480 and 10-15 fps.
- We will tune thresholds and state machine timing using the debug overlay.
- The inner mouth box (drawn inside the mouth region) is used for contact checks.
- Face mesh is enabled by default to track the mouth while turning your head.
- Event logs are written to `logs/events.jsonl`. Enable thumbnails in `config/default.json`.
- When thumbnails are enabled, positives are saved under `logs/positives/` and candidates under `logs/candidates/`.
- Email alerts can be enabled in `config/default.json` under `stimulus.email` (Gmail API settings required).
- Successful sends log `stimulus: "email_sent:<message_id>"` in `logs/events.jsonl`.

## Gmail API setup (OAuth)

1) Create a GCP project and enable the Gmail API.
2) Configure the OAuth consent screen.
3) Create OAuth credentials (Desktop app).
4) Download the OAuth client JSON and save it as `config/gmail_credentials.json`.
5) Run the auth flow:

```bash
PYTHONPATH=src python -m nailbite.auth_gmail --config config/default.json
```

6) Set `stimulus.email.enabled` to `true` and fill `from_addr`/`to_addr` and `body_text`.

## Roadmap (short)

- Implement capture loop with latest-frame buffer.
- Add Mediapipe Hands + lightweight face bbox.
- Implement rule-based contact + state machine.
- Add sound + desktop notification.
- Add jsonl logging and thumbnails.

## Changelog

See `CHANGELOG.readme` for a high-level timeline of major checkpoints.
