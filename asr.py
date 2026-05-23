from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

from utils import (
    Transcript,
    TranscriptSegment,
    VideoMeta,
    build_ytdlp_common_args,
    clean_oral_fillers,
    ensure_dir,
    resolve_downloader_command,
    retry_call,
    run_command,
)


class WhisperASR:
    def __init__(self, config: dict[str, Any]):
        self.config = config
        self.retry_cfg = config.get("retry", {})
        self.asr_cfg = config.get("asr", {})

    def transcribe(self, video: VideoMeta) -> Transcript:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("未设置 OPENAI_API_KEY，无法对无字幕视频进行 Whisper ASR。")

        with tempfile.TemporaryDirectory(prefix="bili_asr_") as tmp:
            tmp_path = Path(tmp)
            raw_audio = self._download_audio(video, tmp_path)
            normalized = tmp_path / "audio_16k.mp3"
            self._normalize_audio(raw_audio, normalized)
            chunks = self._split_if_needed(normalized, tmp_path)
            segments = self._transcribe_chunks(chunks)
        return Transcript(segments=segments, source="Whisper ASR")

    def _download_audio(self, video: VideoMeta, tmp_path: Path) -> Path:
        output_template = str(tmp_path / "source_audio.%(ext)s")
        url = video.url or f"https://www.bilibili.com/video/{video.bvid}"
        command = [
            *resolve_downloader_command(self.config),
            *build_ytdlp_common_args(self.config),
            "-f",
            "bestaudio/best",
            "-o",
            output_template,
            url,
        ]
        run_command(command, **self._retry_kwargs())
        candidates = list(tmp_path.glob("source_audio.*"))
        if not candidates:
            raise RuntimeError("yt-dlp 未生成音频文件。")
        return max(candidates, key=lambda p: p.stat().st_size)

    def _normalize_audio(self, source: Path, target: Path) -> None:
        command = [
            "ffmpeg",
            "-y",
            "-i",
            str(source),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-b:a",
            "64k",
            str(target),
        ]
        run_command(command, **self._retry_kwargs())

    def _split_if_needed(self, audio: Path, tmp_path: Path) -> list[tuple[Path, float]]:
        max_mb = float(self.asr_cfg.get("max_upload_mb", 24))
        if audio.stat().st_size <= max_mb * 1024 * 1024:
            return [(audio, 0.0)]

        chunk_seconds = int(self.asr_cfg.get("chunk_seconds", 1200))
        chunk_dir = ensure_dir(tmp_path / "chunks")
        pattern = str(chunk_dir / "chunk_%03d.mp3")
        command = [
            "ffmpeg",
            "-y",
            "-i",
            str(audio),
            "-f",
            "segment",
            "-segment_time",
            str(chunk_seconds),
            "-reset_timestamps",
            "1",
            "-c",
            "copy",
            pattern,
        ]
        run_command(command, **self._retry_kwargs())
        chunks = sorted(chunk_dir.glob("chunk_*.mp3"))
        if not chunks:
            raise RuntimeError("ffmpeg 未能切分 Whisper 上传音频。")
        return [(path, index * float(chunk_seconds)) for index, path in enumerate(chunks)]

    def _transcribe_chunks(self, chunks: list[tuple[Path, float]]) -> list[TranscriptSegment]:
        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("未安装 openai。请运行 pip install -r requirements.txt。") from exc

        client = OpenAI()
        model = self.asr_cfg.get("model", "whisper-1")
        language = self.config.get("language", "zh")
        segments: list[TranscriptSegment] = []

        for chunk_path, offset in chunks:
            def _call():
                with chunk_path.open("rb") as f:
                    return client.audio.transcriptions.create(
                        model=model,
                        file=f,
                        response_format="verbose_json",
                        language=language,
                        timestamp_granularities=["segment"],
                    )

            response = retry_call(
                _call,
                max_attempts=int(self.retry_cfg.get("max_attempts", 4)),
                base_delay=float(self.retry_cfg.get("base_delay_seconds", 1.5)),
                max_delay=float(self.retry_cfg.get("max_delay_seconds", 30)),
            )
            raw_segments = getattr(response, "segments", None) or []
            if not raw_segments:
                text = clean_oral_fillers(str(getattr(response, "text", "") or ""))
                if text:
                    segments.append(TranscriptSegment(start=offset, end=offset, text=text))
                continue
            for item in raw_segments:
                start = self._field(item, "start", 0.0)
                end = self._field(item, "end", start)
                text = clean_oral_fillers(str(self._field(item, "text", "")))
                if text:
                    segments.append(
                        TranscriptSegment(
                            start=float(start) + offset,
                            end=float(end) + offset,
                            text=text,
                        )
                    )
        return segments

    def _retry_kwargs(self) -> dict[str, Any]:
        return {
            "max_attempts": int(self.retry_cfg.get("max_attempts", 4)),
            "base_delay": float(self.retry_cfg.get("base_delay_seconds", 1.5)),
            "max_delay": float(self.retry_cfg.get("max_delay_seconds", 30)),
        }

    @staticmethod
    def _field(item: Any, name: str, default: Any = None) -> Any:
        if isinstance(item, dict):
            return item.get(name, default)
        return getattr(item, name, default)


def ensure_binaries_available() -> None:
    missing = [name for name in ["ffmpeg", "yt-dlp"] if shutil.which(name) is None]
    if missing:
        raise RuntimeError(f"缺少外部命令: {', '.join(missing)}。请先安装并加入 PATH。")
