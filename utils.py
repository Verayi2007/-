from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence, TypeVar

try:
    import yaml
except ImportError:  # pragma: no cover - handled by load_config
    yaml = None


T = TypeVar("T")


DEFAULT_CONFIG: dict[str, Any] = {
    "output_dir": "notes",
    "temp_dir": ".cache/bili_notes",
    "enable_ocr": True,
    "ocr_interval_seconds": 30,
    "llm_provider": "auto",
    "llm_temperature": 0.2,
    "openai_model": "gpt-4o-mini",
    "deepseek_model": "deepseek-chat",
    "deepseek_base_url": "https://api.deepseek.com",
    "language": "zh",
    "max_context_tokens": 8000,
    "bilibili_request_interval_seconds": 2.0,
    "bilibili_trust_env_proxy": False,
    "request_timeout_seconds": 20,
    "retry": {
        "max_attempts": 4,
        "base_delay_seconds": 1.5,
        "max_delay_seconds": 30,
    },
    "downloader": {
        "command": "yt-dlp",
        "sleep_requests_seconds": 2,
    },
    "asr": {
        "provider": "auto",
        "model": "whisper-1",
        "aliyun_model": "paraformer-v2",
        "aliyun_task_timeout_seconds": 7200,
        "aliyun_poll_interval_seconds": 5,
        "chunk_seconds": 1200,
        "max_upload_mb": 24,
    },
}


@dataclass(slots=True)
class VideoMeta:
    bvid: str
    title: str
    duration: int | None = None
    cid: int | None = None
    aid: int | None = None
    page: int | None = None
    url: str | None = None


@dataclass(slots=True)
class CollectionInfo:
    title: str
    videos: list[VideoMeta] = field(default_factory=list)
    source_url: str | None = None


@dataclass(slots=True)
class TranscriptSegment:
    start: float
    end: float
    text: str


@dataclass(slots=True)
class Transcript:
    segments: list[TranscriptSegment]
    source: str

    def to_markdown_lines(self) -> str:
        return "\n".join(
            f"[{format_timestamp(seg.start)} - {format_timestamp(seg.end)}] {seg.text}"
            for seg in self.segments
            if seg.text.strip()
        )


@dataclass(slots=True)
class OCRItem:
    timestamp: float
    text: str


class AppError(RuntimeError):
    """Base error type for friendly CLI failures."""


class BilibiliPermissionError(AppError):
    """Raised when cookies are missing, expired, or lack purchase permission."""


def deep_merge(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    result = dict(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def load_config(config_path: str | os.PathLike[str] = "config.yaml") -> dict[str, Any]:
    path = Path(config_path)
    config = dict(DEFAULT_CONFIG)
    if not path.exists():
        return config
    if yaml is None:
        raise AppError("检测到 config.yaml，但未安装 PyYAML。请运行 pip install -r requirements.txt。")
    with path.open("r", encoding="utf-8") as f:
        loaded = yaml.safe_load(f) or {}
    if not isinstance(loaded, dict):
        raise AppError("config.yaml 顶层必须是一个 YAML 对象。")
    return deep_merge(config, loaded)


def ensure_dir(path: str | os.PathLike[str]) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def sanitize_filename(name: str, max_length: int = 90) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .")
    cleaned = cleaned or "untitled"
    return cleaned[:max_length].rstrip(" .")


def unique_path(path: Path) -> Path:
    if not path.exists():
        return path
    stem = path.stem
    suffix = path.suffix
    parent = path.parent
    index = 2
    while True:
        candidate = parent / f"{stem}_{index}{suffix}"
        if not candidate.exists():
            return candidate
        index += 1


def format_timestamp(seconds: float | int | None) -> str:
    total = max(0, int(seconds or 0))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def parse_int(value: Any, default: int | None = None) -> int | None:
    try:
        if value is None or value == "":
            return default
        return int(float(value))
    except (TypeError, ValueError):
        return default


def retry_call(
    func: Callable[[], T],
    *,
    max_attempts: int = 4,
    base_delay: float = 1.5,
    max_delay: float = 30,
    retry_exceptions: tuple[type[BaseException], ...] = (Exception,),
    should_retry: Callable[[BaseException], bool] | None = None,
) -> T:
    attempt = 0
    while True:
        try:
            return func()
        except retry_exceptions as exc:
            attempt += 1
            if should_retry and not should_retry(exc):
                raise
            if attempt >= max_attempts:
                raise
            delay = min(max_delay, base_delay * (2 ** (attempt - 1)))
            time.sleep(delay)


def run_command(
    command: Sequence[str],
    *,
    cwd: str | os.PathLike[str] | None = None,
    max_attempts: int = 3,
    base_delay: float = 1.5,
    max_delay: float = 20,
) -> subprocess.CompletedProcess[str]:
    def _run() -> subprocess.CompletedProcess[str]:
        completed = subprocess.run(
            list(command),
            cwd=cwd,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        if completed.returncode != 0:
            snippet = (completed.stderr or completed.stdout or "").strip()
            raise RuntimeError(f"命令执行失败: {' '.join(command)}\n{snippet}")
        return completed

    return retry_call(
        _run,
        max_attempts=max_attempts,
        base_delay=base_delay,
        max_delay=max_delay,
        retry_exceptions=(RuntimeError,),
    )


def build_bilibili_cookie_header() -> str:
    parts: list[str] = []
    env_to_cookie = {
        "BILIBILI_SESSDATA": "SESSDATA",
        "BILIBILI_BUVID3": "buvid3",
        "BILIBILI_BILI_JCT": "bili_jct",
    }
    for env_name, cookie_name in env_to_cookie.items():
        value = os.getenv(env_name)
        if value:
            parts.append(f"{cookie_name}={value}")
    return "; ".join(parts)


def build_ytdlp_common_args(config: dict[str, Any]) -> list[str]:
    downloader_cfg = config.get("downloader", {})
    sleep_seconds = str(downloader_cfg.get("sleep_requests_seconds", 2))
    args = [
        "--no-playlist",
        "--sleep-requests",
        sleep_seconds,
        "--sleep-interval",
        sleep_seconds,
        "--max-sleep-interval",
        sleep_seconds,
    ]
    cookie_header = build_bilibili_cookie_header()
    if cookie_header:
        args.extend(["--add-header", f"Cookie: {cookie_header}"])
    return args


def resolve_downloader_command(config: dict[str, Any]) -> list[str]:
    command = str(config.get("downloader", {}).get("command", "yt-dlp"))
    parts = command.split()
    if shutil.which(parts[0]):
        return parts
    if parts[0] == "yt-dlp":
        return [sys.executable, "-m", "yt_dlp", *parts[1:]]
    return parts


def clean_oral_fillers(text: str) -> str:
    patterns = [
        r"\b(嗯+|呃+|啊+|额+)\b",
        r"(就是说|也就是说|怎么说呢|然后呢|对吧|是不是|这个|那个){2,}",
    ]
    cleaned = text
    for pattern in patterns:
        cleaned = re.sub(pattern, "", cleaned)
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def estimate_tokens(text: str) -> int:
    cjk = len(re.findall(r"[\u4e00-\u9fff]", text))
    non_cjk = max(0, len(text) - cjk)
    return cjk + max(1, non_cjk // 4)


def chunk_segments_by_tokens(
    segments: Sequence[TranscriptSegment],
    *,
    max_tokens: int,
) -> list[list[TranscriptSegment]]:
    chunks: list[list[TranscriptSegment]] = []
    current: list[TranscriptSegment] = []
    current_tokens = 0

    for segment in segments:
        line = f"{format_timestamp(segment.start)} {segment.text}"
        tokens = max(1, estimate_tokens(line))
        if current and current_tokens + tokens > max_tokens:
            chunks.append(current)
            current = []
            current_tokens = 0
        current.append(segment)
        current_tokens += tokens

    if current:
        chunks.append(current)
    return chunks


def chunk_text_by_tokens(text: str, *, max_tokens: int) -> list[str]:
    lines = text.splitlines()
    chunks: list[str] = []
    current: list[str] = []
    current_tokens = 0
    for line in lines:
        tokens = max(1, estimate_tokens(line))
        if current and current_tokens + tokens > max_tokens:
            chunks.append("\n".join(current))
            current = []
            current_tokens = 0
        current.append(line)
        current_tokens += tokens
    if current:
        chunks.append("\n".join(current))
    return chunks


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def read_text_files(paths: Iterable[Path]) -> str:
    parts: list[str] = []
    for path in paths:
        parts.append(f"\n\n# 文件: {path.name}\n")
        parts.append(path.read_text(encoding="utf-8", errors="ignore"))
    return "\n".join(parts)
