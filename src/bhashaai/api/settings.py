"""Configuration for the CPU-only, localhost API coordinator."""

import os
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[3]


def _boolean(values, name, default=False):
    value = values.get(name, str(default))
    if not isinstance(value, str) or value.strip().lower() not in {"true", "false", "1", "0"}:
        raise ValueError(f"{name} must be true or false.")
    return value.strip().lower() in {"true", "1"}


def _configuration(env_file):
    """Read only the real project .env, with explicit process variables taking precedence."""
    values = {}
    if env_file.is_file():
        from dotenv import dotenv_values

        with env_file.open("rb") as stream:
            bom = stream.read(2)
        # Windows PowerShell may write UTF-16; UTF-8 with a BOM is also common.
        encoding = "utf-16" if bom in {b"\xff\xfe", b"\xfe\xff"} else "utf-8-sig"
        values.update(dotenv_values(env_file, encoding=encoding))
    values.update(os.environ)
    return values


@dataclass(frozen=True)
class Settings:
    host: str = "127.0.0.1"
    port: int = 8000
    cors_origins: tuple[str, ...] = ("http://localhost:5173", "http://127.0.0.1:5173")
    experimental_enabled: bool = False
    queue_capacity: int = 8
    retained_jobs: int = 128
    retention_seconds: float = 1800
    job_timeout_seconds: float = 1800
    worker_stop_seconds: float = 5
    worker_idle_seconds: float = 120
    model_cache: Path | None = None
    adapter_dir: Path | None = None
    temp_dir: Path | None = None

    def __post_init__(self):
        if self.host not in {"127.0.0.1", "localhost"}:
            raise ValueError("The Phase 6A service requires a loopback host.")
        if not 1 <= self.port <= 65535 or not 1 <= self.queue_capacity < self.retained_jobs <= 1024:
            raise ValueError("Invalid API port or job capacity.")
        import math
        if not math.isfinite(self.worker_idle_seconds) or self.worker_idle_seconds < 0:
            raise ValueError("Worker idle seconds must be finite and nonnegative.")
        if any(not math.isfinite(value) or value <= 0 for value in (
                self.retention_seconds, self.job_timeout_seconds, self.worker_stop_seconds)):
            raise ValueError("API timeouts and retention must be positive finite values.")
        for origin in self.cors_origins:
            parsed = urlsplit(origin)
            if (parsed.scheme not in {"http", "https"} or parsed.hostname not in {"localhost", "127.0.0.1"}
                    or parsed.path or parsed.query or parsed.fragment or parsed.username or parsed.password):
                raise ValueError("CORS origins must be exact localhost HTTP(S) origins.")
            # Accessing port validates malformed or out-of-range ports.
            parsed.port

    @classmethod
    def from_env(cls, *, env_file=None):
        values = _configuration(Path(env_file) if env_file is not None else ROOT / ".env")
        def location(name):
            value = values.get(name)
            return (ROOT / value).resolve() if value else None

        origins = values.get("BHAASHAAI_CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173")
        return cls(host=values.get("BHAASHAAI_API_HOST", "127.0.0.1"),
                   port=int(values.get("BHAASHAAI_API_PORT", "8000")),
                   cors_origins=tuple(origin.strip() for origin in origins.split(",") if origin.strip()),
                   experimental_enabled=_boolean(values, "BHAASHAAI_ENABLE_EXPERIMENTAL"),
                   queue_capacity=int(values.get("BHAASHAAI_QUEUE_CAPACITY", "8")),
                   retained_jobs=int(values.get("BHAASHAAI_RETAINED_JOBS", "128")),
                   retention_seconds=float(values.get("BHAASHAAI_RETENTION_SECONDS", "1800")),
                   job_timeout_seconds=float(values.get("BHAASHAAI_JOB_TIMEOUT_SECONDS", "1800")),
                   worker_stop_seconds=float(values.get("BHAASHAAI_WORKER_STOP_SECONDS", "5")),
                   worker_idle_seconds=float(values.get("BHAASHAAI_WORKER_IDLE_SECONDS", "120")),
                   model_cache=location("BHAASHAAI_MODEL_CACHE"),
                   adapter_dir=location("BHAASHAAI_ADAPTER_DIR"),
                   temp_dir=location("BHAASHAAI_TEMP_DIR"))
