from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path
from typing import Any

import requests

from utils import (
    Transcript,
    TranscriptSegment,
    VideoMeta,
    build_ytdlp_common_args,
    clean_oral_fillers,
    resolve_downloader_command,
    retry_call,
    run_command,
)


class AliyunASR:
    TASK_ENDPOINT = "https://dashscope.aliyuncs.com/api/v1/services/audio/asr/transcription"
    TASK_STATUS_ENDPOINT = "https://dashscope.aliyuncs.com/api/v1/tasks/{task_id}"

    def __init__(self, config: dict[str, Any]):
        self.config = config
        self.retry_cfg = config.get("retry", {})
        self.asr_cfg = config.get("asr", {})
        self.model = self.asr_cfg.get("aliyun_model", "paraformer-v2")
        self.timeout_seconds = int(self.asr_cfg.get("aliyun_task_timeout_seconds", 7200))
        self.poll_interval = float(self.asr_cfg.get("aliyun_poll_interval_seconds", 5))
        self.api_key = os.getenv("DASHSCOPE_API_KEY") or os.getenv("ALIYUN_DASHSCOPE_API_KEY")
        if not self.api_key:
            raise RuntimeError("未设置 DASHSCOPE_API_KEY，无法使用阿里云百炼 ASR。")

    def transcribe(self, video: VideoMeta) -> Transcript:
        with tempfile.TemporaryDirectory(prefix="bili_aliyun_asr_") as tmp:
            tmp_path = Path(tmp)
            audio_path = self._download_audio(video, tmp_path)
            oss_url = self._upload_to_dashscope_oss(audio_path)
            task_id = self._create_task(oss_url)
            result_payload = self._wait_for_task(task_id)
            transcription_url = self._extract_transcription_url(result_payload)
            transcription = self._download_transcription(transcription_url)
            segments = self._parse_segments(transcription)

        if not segments:
            raise RuntimeError("阿里云 ASR 返回结果中没有可用文本。")
        return Transcript(segments=segments, source="阿里云百炼 ASR")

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
            raise RuntimeError("yt-dlp 未生成音频文件，无法提交阿里云 ASR。")
        return max(candidates, key=lambda p: p.stat().st_size)

    def _upload_to_dashscope_oss(self, audio_path: Path) -> str:
        try:
            from dashscope.utils.oss_utils import OssUtils
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("未安装 dashscope。请运行 pip install -r requirements.txt。") from exc

        def _call() -> str:
            file_url, _ = OssUtils.upload(
                model=self.model,
                file_path=str(audio_path),
                api_key=self.api_key,
            )
            return file_url

        return retry_call(_call, **self._retry_kwargs())

    def _create_task(self, oss_url: str) -> str:
        headers = self._headers()
        headers["X-DashScope-Async"] = "enable"
        headers["X-DashScope-OssResourceResolve"] = "enable"
        payload = {
            "model": self.model,
            "input": {"file_urls": [oss_url]},
            "parameters": {
                "language_hints": [self.config.get("language", "zh")],
            },
        }

        def _call() -> dict:
            response = requests.post(
                self.TASK_ENDPOINT,
                headers=headers,
                json=payload,
                timeout=60,
            )
            response.raise_for_status()
            return response.json()

        data = retry_call(_call, **self._retry_kwargs())
        task_id = (data.get("output") or {}).get("task_id") or data.get("task_id")
        if not task_id:
            raise RuntimeError(f"阿里云 ASR 未返回 task_id: {data}")
        return str(task_id)

    def _wait_for_task(self, task_id: str) -> dict:
        deadline = time.monotonic() + self.timeout_seconds
        url = self.TASK_STATUS_ENDPOINT.format(task_id=task_id)
        last_payload: dict[str, Any] | None = None

        while time.monotonic() < deadline:
            def _call() -> dict:
                response = requests.get(url, headers=self._headers(), timeout=60)
                response.raise_for_status()
                return response.json()

            payload = retry_call(_call, **self._retry_kwargs())
            last_payload = payload
            output = payload.get("output") or {}
            status = str(output.get("task_status") or payload.get("task_status") or "").upper()
            if status == "SUCCEEDED":
                return payload
            if status in {"FAILED", "CANCELED", "UNKNOWN"}:
                message = output.get("message") or payload.get("message") or payload
                raise RuntimeError(f"阿里云 ASR 任务失败: {message}")
            time.sleep(self.poll_interval)

        raise RuntimeError(f"阿里云 ASR 任务超时: {last_payload}")

    def _download_transcription(self, transcription_url: str) -> dict:
        def _call() -> dict:
            response = requests.get(transcription_url, timeout=120)
            response.raise_for_status()
            return response.json()

        return retry_call(_call, **self._retry_kwargs())

    @staticmethod
    def _extract_transcription_url(payload: dict) -> str:
        output = payload.get("output") or {}
        results = output.get("results") or payload.get("results") or []
        for item in results:
            url = item.get("transcription_url") or item.get("url")
            if url:
                return str(url)
        raise RuntimeError(f"阿里云 ASR 完成但未返回 transcription_url: {payload}")

    def _parse_segments(self, payload: Any) -> list[TranscriptSegment]:
        sentence_items = self._find_sentence_items(payload)
        segments: list[TranscriptSegment] = []
        for item in sentence_items:
            text = clean_oral_fillers(str(item.get("text") or item.get("sentence") or ""))
            if not text:
                continue
            start = self._seconds(item.get("begin_time", item.get("start_time", item.get("start", 0))))
            end = self._seconds(item.get("end_time", item.get("end", start)))
            segments.append(TranscriptSegment(start=start, end=end, text=text))

        if segments:
            segments.sort(key=lambda seg: (seg.start, seg.end, seg.text))
            return self._dedupe_segments(segments)

        all_text = "\n".join(self._find_text_values(payload))
        all_text = clean_oral_fillers(all_text)
        if all_text:
            return [TranscriptSegment(start=0, end=0, text=all_text)]
        return []

    @classmethod
    def _find_sentence_items(cls, node: Any) -> list[dict]:
        found: list[dict] = []
        if isinstance(node, dict):
            if (
                ("text" in node or "sentence" in node)
                and any(key in node for key in ["begin_time", "start_time", "start"])
            ):
                found.append(node)
            for value in node.values():
                found.extend(cls._find_sentence_items(value))
        elif isinstance(node, list):
            for item in node:
                found.extend(cls._find_sentence_items(item))
        return found

    @classmethod
    def _find_text_values(cls, node: Any) -> list[str]:
        values: list[str] = []
        if isinstance(node, dict):
            for key, value in node.items():
                if key == "text" and isinstance(value, str):
                    values.append(value)
                else:
                    values.extend(cls._find_text_values(value))
        elif isinstance(node, list):
            for item in node:
                values.extend(cls._find_text_values(item))
        return values

    @staticmethod
    def _seconds(value: Any) -> float:
        try:
            number = float(value or 0)
        except (TypeError, ValueError):
            return 0.0
        if number > 1000:
            return number / 1000.0
        return number

    @staticmethod
    def _dedupe_segments(segments: list[TranscriptSegment]) -> list[TranscriptSegment]:
        deduped: list[TranscriptSegment] = []
        seen: set[tuple[int, int, str]] = set()
        for segment in segments:
            key = (int(segment.start * 1000), int(segment.end * 1000), segment.text)
            if key in seen:
                continue
            seen.add(key)
            deduped.append(segment)
        return deduped

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def _retry_kwargs(self) -> dict[str, Any]:
        return {
            "max_attempts": int(self.retry_cfg.get("max_attempts", 4)),
            "base_delay": float(self.retry_cfg.get("base_delay_seconds", 1.5)),
            "max_delay": float(self.retry_cfg.get("max_delay_seconds", 30)),
        }
