from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

from utils import OCRItem, VideoMeta, build_ytdlp_common_args, clean_oral_fillers, ensure_dir, run_command


class FrameOCR:
    def __init__(self, config: dict[str, Any]):
        self.config = config
        self.retry_cfg = config.get("retry", {})
        self.downloader = config.get("downloader", {}).get("command", "yt-dlp")
        self.interval = int(config.get("ocr_interval_seconds", 30))
        self._ocr_engine = None

    def extract(self, video: VideoMeta) -> list[OCRItem]:
        self._ensure_ocr_engine()
        with tempfile.TemporaryDirectory(prefix="bili_ocr_") as tmp:
            tmp_path = Path(tmp)
            video_file = self._download_video(video, tmp_path)
            frame_dir = ensure_dir(tmp_path / "frames")
            self._extract_frames(video_file, frame_dir)
            return self._run_ocr(frame_dir)

    def _download_video(self, video: VideoMeta, tmp_path: Path) -> Path:
        output_template = str(tmp_path / "source_video.%(ext)s")
        url = video.url or f"https://www.bilibili.com/video/{video.bvid}"
        command = [
            self.downloader,
            *build_ytdlp_common_args(self.config),
            "-f",
            "bestvideo[ext=mp4]/bestvideo/best",
            "-o",
            output_template,
            url,
        ]
        run_command(command, **self._retry_kwargs())
        candidates = list(tmp_path.glob("source_video.*"))
        if not candidates:
            raise RuntimeError("yt-dlp 未生成视频文件，无法 OCR。")
        return max(candidates, key=lambda p: p.stat().st_size)

    def _extract_frames(self, video_file: Path, frame_dir: Path) -> None:
        interval = max(1, self.interval)
        command = [
            "ffmpeg",
            "-y",
            "-i",
            str(video_file),
            "-vf",
            f"fps=1/{interval}",
            str(frame_dir / "frame_%06d.jpg"),
        ]
        run_command(command, **self._retry_kwargs())

    def _run_ocr(self, frame_dir: Path) -> list[OCRItem]:
        items: list[OCRItem] = []
        assert self._ocr_engine is not None
        for index, frame in enumerate(sorted(frame_dir.glob("frame_*.jpg"))):
            result = self._ocr_engine.ocr(str(frame), cls=True)
            texts: list[str] = []
            for page in result or []:
                for line in page or []:
                    if len(line) >= 2 and isinstance(line[1], (list, tuple)):
                        text = str(line[1][0]).strip()
                        if text:
                            texts.append(text)
            text = clean_oral_fillers("；".join(texts))
            if text:
                items.append(OCRItem(timestamp=index * float(self.interval), text=text))
        return items

    def _ensure_ocr_engine(self) -> None:
        if self._ocr_engine is not None:
            return
        try:
            from paddleocr import PaddleOCR
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "开启了 OCR，但未安装 paddleocr。请安装依赖，或使用 --no-ocr 关闭。"
            ) from exc
        self._ocr_engine = PaddleOCR(use_angle_cls=True, lang="ch", show_log=False)

    def _retry_kwargs(self) -> dict[str, Any]:
        return {
            "max_attempts": int(self.retry_cfg.get("max_attempts", 4)),
            "base_delay": float(self.retry_cfg.get("base_delay_seconds", 1.5)),
            "max_delay": float(self.retry_cfg.get("max_delay_seconds", 30)),
        }
