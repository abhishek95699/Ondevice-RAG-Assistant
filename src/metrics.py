import time
from dataclasses import dataclass
import psutil


@dataclass
class RunTelemetry:
    elapsed_sec: float
    rss_before_mb: float
    rss_after_mb: float
    rss_peak_mb: float
    is_cold: bool


def get_rss_mb() -> float:
    proc = psutil.Process()
    return round(proc.memory_info().rss / (1024 * 1024), 2)


class TelemetryTimer:
    def __init__(self, is_cold: bool = False) -> None:
        self.is_cold = is_cold
        self.start = 0.0
        self.rss_before = 0.0
        self.rss_peak = 0.0

    def __enter__(self) -> "TelemetryTimer":
        self.rss_before = get_rss_mb()
        self.rss_peak = self.rss_before
        self.start = time.perf_counter()
        return self

    def tick(self) -> None:
        cur = get_rss_mb()
        if cur > self.rss_peak:
            self.rss_peak = cur

    def __exit__(self, exc_type, exc, tb) -> None:
        self.tick()
        self.elapsed_sec = round(time.perf_counter() - self.start, 3)
        self.rss_after = get_rss_mb()

    def to_telemetry(self) -> RunTelemetry:
        return RunTelemetry(
            elapsed_sec=self.elapsed_sec,
            rss_before_mb=self.rss_before,
            rss_after_mb=self.rss_after,
            rss_peak_mb=self.rss_peak,
            is_cold=self.is_cold,
        )
