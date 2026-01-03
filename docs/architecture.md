# Architecture notes

This project uses a modular pipeline so each piece can be swapped without rewriting the rest:

- Capture: latest-frame buffer to avoid lag.
- Inference: CPU hand landmarks + face bbox.
- Features: fingertip-to-mouth distance and inside-mouth checks.
- Episode: debounce state machine.
- Stimulus: sound + desktop notify first; add email/sms/bulb later.
- Logging: jsonl episodes + optional thumbnails.

The intent is to keep v1 CPU-friendly and debuggable, then replace the rule-based contact score with a lightweight classifier using collected logs.
