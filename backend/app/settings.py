import os
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import re

ID_PATTERN = r"^[A-Za-z0-9_.-]{1,64}$"


def digest(text: str) -> bytes:
    return sha256(text.encode()).digest()


@dataclass(frozen=True)
class Principal:
    user_id: str
    admin: bool = False


@dataclass(frozen=True)
class Settings:
    env: str
    keys: tuple[tuple[bytes, Principal], ...]
    cors_origins: tuple[str, ...]
    analyze_rate: int
    read_rate: int
    max_body_bytes: int
    data_dir: Path
    retention_days: int
    log_level: str
    static_dir: Path

    @classmethod
    def from_env(cls):
        env = os.getenv("MAYBEE_ENV", "prod")
        if env not in {"dev", "prod"}:
            raise ValueError("MAYBEE_ENV must be dev or prod")
        keys = {}
        raw_keys = os.getenv("MAYBEE_API_KEYS", "")
        for entry in raw_keys.split(",") if raw_keys else ():
            fields = entry.strip().split(":")
            if (len(fields) not in {2, 3} or not re.fullmatch(ID_PATTERN, fields[1])
                    or (len(fields) == 3 and fields[2] != "admin")
                    or not re.fullmatch(r"[!-~]+", fields[0])):
                raise ValueError("Malformed MAYBEE_API_KEYS entry; expected key:user_id[:admin]")
            key, user_id, *role = fields
            if len(key) < 24:
                raise ValueError("MAYBEE_API_KEYS keys must be at least 24 characters")
            key_digest = digest(key)
            if key_digest in keys:
                raise ValueError("MAYBEE_API_KEYS contains a duplicate key")
            keys[key_digest] = Principal(user_id, bool(role))
        if env == "prod" and not keys:
            raise ValueError("MAYBEE_API_KEYS is required in prod")

        def number(name, default, minimum=1):
            try:
                value = int(os.getenv(name, str(default)))
                if value >= minimum:
                    return value
            except ValueError:
                pass
            raise ValueError(f"{name} must be an integer >= {minimum}")

        origins = os.getenv("MAYBEE_CORS_ORIGINS", "http://127.0.0.1:5173,http://localhost:5173"
                            if env == "dev" else "")
        cors_origins = tuple(origin.strip() for origin in origins.split(",") if origin.strip())
        if "*" in cors_origins:
            raise ValueError("MAYBEE_CORS_ORIGINS requires explicit origins")
        level = os.getenv("MAYBEE_LOG_LEVEL", "INFO").upper()
        if level not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
            raise ValueError("Invalid MAYBEE_LOG_LEVEL")
        return cls(env, tuple(keys.items()), cors_origins,
                   number("MAYBEE_RATE_ANALYZE_PER_MIN", 30),
                   number("MAYBEE_RATE_READ_PER_MIN", 300),
                   number("MAYBEE_MAX_BODY_BYTES", 16384),
                   Path(os.getenv("MAYBEE_DATA_DIR", "./data")).expanduser().absolute(),
                   number("MAYBEE_RETENTION_DAYS", 90, 0), level,
                   Path(os.getenv("MAYBEE_STATIC_DIR", str(
                       Path(__file__).resolve().parents[2] / "frontend" / "dist"))).expanduser().resolve())
