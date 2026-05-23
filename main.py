from __future__ import annotations

import argparse
import logging
import os
import sys
import traceback
from pathlib import Path

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    tqdm = None

from aliyun_asr import AliyunASR
from asr import WhisperASR
from bilibili_client import BilibiliClient
from note_generator import NoteGenerator
from ocr import FrameOCR
from subtitle_extractor import SubtitleExtractor
from utils import (
    AppError,
    BilibiliPermissionError,
    CollectionInfo,
    Transcript,
    VideoMeta,
    ensure_dir,
    load_config,
    sanitize_filename,
    unique_path,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="B站网课自动学习笔记生成工具")
    parser.add_argument("url", help="B站合集、系列、课堂 ss 链接，或单个 BV 视频链接")
    parser.add_argument("--config", default="config.yaml", help="配置文件路径，默认 config.yaml")
    parser.add_argument("--output-dir", help="覆盖配置中的输出目录")
    parser.add_argument("--no-ocr", action="store_true", help="关闭板书/PPT OCR")
    parser.add_argument("--ocr-interval", type=int, help="OCR 抽帧间隔秒数，默认 30")
    parser.add_argument(
        "--llm-provider",
        choices=["auto", "openai", "deepseek"],
        help="笔记生成模型供应商，默认 auto",
    )
    parser.add_argument("--model", help="笔记生成模型名，默认读取 config.yaml")
    parser.add_argument("--concurrency", type=int, default=1, help="保留参数。按 B站限制固定为 1")
    parser.add_argument("--skip-summary", action="store_true", help="只生成单视频笔记，不生成综合报告")
    parser.add_argument(
        "--asr-provider",
        choices=["auto", "openai", "aliyun", "none"],
        help="无字幕时使用的 ASR 服务，默认 auto",
    )
    parser.add_argument("--limit", type=int, help="只处理前 N 个视频，便于低成本验证")
    return parser.parse_args()


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )


def apply_cli_overrides(config: dict, args: argparse.Namespace) -> dict:
    if args.output_dir:
        config["output_dir"] = args.output_dir
    if args.no_ocr:
        config["enable_ocr"] = False
    if args.ocr_interval:
        config["ocr_interval_seconds"] = args.ocr_interval
    if args.llm_provider:
        config["llm_provider"] = args.llm_provider
    if args.model:
        config["llm_model"] = args.model
    if args.asr_provider:
        config.setdefault("asr", {})["provider"] = args.asr_provider
    if args.concurrency != 1:
        logging.warning("按 B站频率限制，并发数固定为 1；已忽略 --concurrency=%s。", args.concurrency)
    return config


def log_failure(failed_log: Path, video: VideoMeta | None, exc: BaseException, *, context: str) -> None:
    title = video.title if video else "COURSE"
    bvid = video.bvid if video else "-"
    failed_log.parent.mkdir(parents=True, exist_ok=True)
    with failed_log.open("a", encoding="utf-8") as f:
        f.write(f"[{context}] {title} ({bvid})\n")
        f.write(f"{type(exc).__name__}: {exc}\n")
        f.write(traceback.format_exc())
        f.write("\n" + "=" * 80 + "\n")


def ensure_video_cid(client: BilibiliClient, video: VideoMeta) -> VideoMeta:
    if video.cid:
        return video
    detail = client.get_video_detail(video.bvid)
    return VideoMeta(
        bvid=video.bvid,
        title=video.title or detail.title,
        duration=video.duration or detail.duration,
        cid=detail.cid,
        aid=video.aid or detail.aid,
        page=video.page or detail.page,
        url=video.url or detail.url,
    )


def extract_transcript(
    video: VideoMeta,
    subtitle_extractor: SubtitleExtractor,
    asr: object | None,
) -> Transcript:
    if not video.cid:
        raise RuntimeError("缺少 cid，无法读取字幕。")
    transcript = subtitle_extractor.extract(video.bvid, video.cid)
    if transcript and transcript.segments:
        logging.info("已获取官方字幕: %s", video.title)
        return transcript
    if asr is None:
        raise RuntimeError(
            "该视频没有官方字幕，且当前没有可用 ASR 服务。DeepSeek 可用于生成笔记，"
            "但不能替代语音转文字。"
        )
    logging.info("无官方字幕，开始 ASR 转写: %s", video.title)
    return asr.transcribe(video)


def build_asr(config: dict) -> object | None:
    provider = str((config.get("asr") or {}).get("provider", "auto")).lower()
    if provider == "none":
        return None
    if provider == "openai":
        return WhisperASR(config)
    if provider == "aliyun":
        return AliyunASR(config)
    if provider == "auto":
        if os.getenv("OPENAI_API_KEY"):
            return WhisperASR(config)
        if os.getenv("DASHSCOPE_API_KEY") or os.getenv("ALIYUN_DASHSCOPE_API_KEY"):
            return AliyunASR(config)
        return None
    raise RuntimeError("asr.provider 仅支持 auto、openai、aliyun、none。")


def generate_notes_for_collection(
    collection: CollectionInfo,
    config: dict,
    client: BilibiliClient,
    *,
    skip_summary: bool,
) -> Path:
    course_dir = ensure_dir(Path(config["output_dir"]) / sanitize_filename(collection.title))
    failed_log = course_dir / "failed.log"
    if failed_log.exists():
        failed_log.unlink()

    subtitle_extractor = SubtitleExtractor(client)
    asr = build_asr(config)
    note_generator = NoteGenerator(config)
    ocr = FrameOCR(config) if config.get("enable_ocr", True) else None
    note_paths: list[Path] = []

    videos = collection.videos[: config.get("_limit")] if config.get("_limit") else collection.videos
    iterator = videos
    if tqdm is not None:
        iterator = tqdm(videos, desc="生成笔记", unit="video")

    for index, original_video in enumerate(iterator, start=1):
        try:
            video = ensure_video_cid(client, original_video)
            transcript = extract_transcript(video, subtitle_extractor, asr)

            ocr_items = []
            if ocr:
                try:
                    logging.info("开始 OCR 抽帧识别: %s", video.title)
                    ocr_items = ocr.extract(video)
                except Exception as exc:  # OCR is optional; keep the video flow alive.
                    logging.warning("OCR 失败，继续生成字幕笔记: %s", exc)
                    log_failure(failed_log, video, exc, context="OCR_CONTINUED")

            markdown = note_generator.generate_video_note(video, transcript, ocr_items)
            filename = f"{index:02d}_{sanitize_filename(video.title)}.md"
            note_path = unique_path(course_dir / filename)
            note_path.write_text(markdown + "\n", encoding="utf-8")
            note_paths.append(note_path)
            logging.info("已生成: %s", note_path)
        except Exception as exc:
            logging.error("视频处理失败，已跳过: %s | %s", original_video.title, exc)
            log_failure(failed_log, original_video, exc, context="VIDEO_FAILED")
            continue

    if not skip_summary and note_paths:
        try:
            summary = note_generator.generate_course_summary(collection.title, note_paths)
            (course_dir / "FULL_SUMMARY.md").write_text(summary + "\n", encoding="utf-8")
            logging.info("已生成综合报告: %s", course_dir / "FULL_SUMMARY.md")
        except Exception as exc:
            logging.error("综合报告生成失败: %s", exc)
            log_failure(failed_log, None, exc, context="SUMMARY_FAILED")

    return course_dir


def main() -> int:
    setup_logging()
    args = parse_args()
    try:
        config = apply_cli_overrides(load_config(args.config), args)
        client = BilibiliClient(config)
        logging.info("正在读取合集信息...")
        collection = client.get_collection_info(args.url)
        if args.limit:
            config["_limit"] = args.limit
        logging.info("课程: %s，共 %s 个视频", collection.title, len(collection.videos))
        output_dir = generate_notes_for_collection(
            collection,
            config,
            client,
            skip_summary=args.skip_summary,
        )
        logging.info("完成。输出目录: %s", output_dir.resolve())
        return 0
    except BilibiliPermissionError as exc:
        logging.error("%s", exc)
        return 2
    except (AppError, ValueError, RuntimeError) as exc:
        logging.error("%s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
