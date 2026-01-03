"""Episode state machine with debounce and hysteresis."""


class EpisodeDetector:
    def __init__(self, min_start_s: float, end_gap_s: float, min_duration_s: float):
        self.min_start_s = min_start_s
        self.end_gap_s = end_gap_s
        self.min_duration_s = min_duration_s
        self.state = "IDLE"
        self._candidate_start = None
        self._active_start = None
        self._last_contact = None

    def update(self, ts: float, contact_positive: bool):
        events = []

        if contact_positive:
            self._last_contact = ts

        if self.state == "IDLE":
            if contact_positive:
                self.state = "CANDIDATE"
                self._candidate_start = ts
                events.append({"type": "candidate_start", "ts": ts})
        elif self.state == "CANDIDATE":
            if contact_positive:
                if ts - (self._candidate_start or ts) >= self.min_start_s:
                    self.state = "ACTIVE"
                    self._active_start = ts
                    events.append({"type": "start", "ts": ts})
            else:
                events.append({"type": "candidate_abort", "ts": ts})
                self.state = "IDLE"
                self._candidate_start = None
        elif self.state == "ACTIVE":
            if not contact_positive:
                if self._last_contact is None:
                    self._last_contact = ts
                if ts - (self._last_contact or ts) >= self.end_gap_s:
                    start_ts = self._active_start or ts
                    duration = ts - start_ts
                    if duration >= self.min_duration_s:
                        events.append(
                            {
                                "type": "end",
                                "ts": ts,
                                "start_ts": start_ts,
                                "duration": duration,
                            }
                        )
                    self.state = "IDLE"
                    self._active_start = None
                    self._candidate_start = None
                    self._last_contact = None

        return events
