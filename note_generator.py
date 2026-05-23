from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from utils import (
    OCRItem,
    Transcript,
    TranscriptSegment,
    VideoMeta,
    chunk_segments_by_tokens,
    chunk_text_by_tokens,
    clean_oral_fillers,
    estimate_tokens,
    format_timestamp,
    read_text_files,
    retry_call,
)


REQUIRED_SECTIONS = ["视频摘要", "核心知识点", "详细时间线内容", "重点提炼"]


class NoteGenerator:
    def __init__(self, config: dict[str, Any]):
        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("未安装 openai。请运行 pip install -r requirements.txt。") from exc

        self.config = config
        provider = str(config.get("llm_provider", "auto")).lower()
        if provider == "auto":
            provider = "openai" if os.getenv("OPENAI_API_KEY") else "deepseek"

        if provider == "openai":
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise RuntimeError("llm_provider=openai，但未设置 OPENAI_API_KEY。")
            self.client = OpenAI(api_key=api_key)
            self.model = config.get("llm_model") or config.get("openai_model", "gpt-4o-mini")
            self.provider_label = "OpenAI"
        elif provider == "deepseek":
            api_key = os.getenv("DEEPSEEK_API_KEY")
            if not api_key:
                raise RuntimeError("llm_provider=deepseek，但未设置 DEEPSEEK_API_KEY。")
            self.client = OpenAI(
                api_key=api_key,
                base_url=config.get("deepseek_base_url", "https://api.deepseek.com"),
            )
            self.model = config.get("llm_model") or config.get("deepseek_model", "deepseek-chat")
            self.provider_label = "DeepSeek"
        else:
            raise RuntimeError("llm_provider 仅支持 auto、openai、deepseek。")

        self.temperature = float(
            config.get("llm_temperature", config.get("openai_temperature", 0.2))
        )
        self.max_context_tokens = int(config.get("max_context_tokens", 8000))
        retry_cfg = config.get("retry", {})
        self.retry_kwargs = {
            "max_attempts": int(retry_cfg.get("max_attempts", 4)),
            "base_delay": float(retry_cfg.get("base_delay_seconds", 1.5)),
            "max_delay": float(retry_cfg.get("max_delay_seconds", 30)),
        }

    def generate_video_note(
        self,
        video: VideoMeta,
        transcript: Transcript,
        ocr_items: list[OCRItem] | None = None,
    ) -> str:
        if not transcript.segments:
            raise RuntimeError("没有可用于生成笔记的字幕或转写内容。")

        ocr_text = self._format_ocr(ocr_items or [])
        per_chunk_limit = max(1000, self.max_context_tokens - 1800)
        chunks = chunk_segments_by_tokens(transcript.segments, max_tokens=per_chunk_limit)

        if len(chunks) == 1:
            transcript_text = self._format_segments(chunks[0])
            note = self._call_chat(
                self._video_note_messages(video, transcript.source, transcript_text, ocr_text)
            )
        else:
            partials: list[str] = []
            for index, chunk in enumerate(chunks, start=1):
                partials.append(
                    self._call_chat(
                        self._chunk_note_messages(
                            video,
                            transcript.source,
                            self._format_segments(chunk),
                            index,
                            len(chunks),
                        )
                    )
                )
            note = self._call_chat(
                self._merge_note_messages(video, transcript.source, "\n\n".join(partials), ocr_text)
            )

        note = self._ensure_contract(video, transcript.source, note)
        return clean_oral_fillers(note)

    def generate_course_summary(self, course_title: str, note_paths: list[Path]) -> str:
        if not note_paths:
            raise RuntimeError("没有成功生成的视频笔记，无法生成综合分析报告。")
        combined = read_text_files(note_paths)
        chunk_limit = max(1500, self.max_context_tokens - 1800)
        chunks = chunk_text_by_tokens(combined, max_tokens=chunk_limit)

        if len(chunks) == 1:
            return self._remove_summary_preamble(
                self._call_chat(self._summary_messages(course_title, chunks[0]))
            )

        digests: list[str] = []
        for index, chunk in enumerate(chunks, start=1):
            digests.append(
                self._call_chat(
                    [
                        self._system_message(),
                        {
                            "role": "user",
                            "content": (
                                f"课程《{course_title}》共有多份视频笔记。"
                                f"下面是第 {index}/{len(chunks)} 组内容。请提炼本组的知识点、"
                                "先后依赖、易混概念、可复习问题，保持简洁。\n\n"
                                f"{chunk}"
                            ),
                        },
                    ]
                )
            )
        return self._remove_summary_preamble(
            self._call_chat(self._summary_messages(course_title, "\n\n".join(digests)))
        )

    def _call_chat(self, messages: list[dict[str, str]]) -> str:
        def _call():
            return self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=self.temperature,
            )

        response = retry_call(_call, **self.retry_kwargs)
        content = response.choices[0].message.content if response.choices else ""
        if not content:
            raise RuntimeError(f"{self.provider_label} 返回了空内容。")
        return content.strip()

    def _video_note_messages(
        self,
        video: VideoMeta,
        source: str,
        transcript_text: str,
        ocr_text: str,
    ) -> list[dict[str, str]]:
        return [
            self._system_message(),
            {
                "role": "user",
                "content": (
                    "请根据下面的视频材料生成一份结构化学习笔记，必须使用 Markdown，"
                    "必须包含且仅以这些二级标题组织主体内容：\n"
                    "## 视频摘要\n## 核心知识点\n## 详细时间线内容\n## 重点提炼\n\n"
                    "要求：书面语表达；去除口语填充词；详细时间线必须带时间戳；"
                    "核心知识点用分点整理；不要编造材料中没有出现的内容；"
                    "不要输出寒暄、确认语或“好的”等开场白。\n\n"
                    f"视频标题：{video.title}\n"
                    f"BV号：{video.bvid}\n"
                    f"内容来源：{source}\n\n"
                    f"字幕/转写：\n{transcript_text}\n\n"
                    f"OCR 板书/PPT 文本（可能为空）：\n{ocr_text or '无'}"
                ),
            },
        ]

    def _chunk_note_messages(
        self,
        video: VideoMeta,
        source: str,
        transcript_text: str,
        index: int,
        total: int,
    ) -> list[dict[str, str]]:
        return [
            self._system_message(),
            {
                "role": "user",
                "content": (
                    f"视频《{video.title}》内容较长。下面是第 {index}/{total} 段材料，"
                    "请生成用于最终合并的阶段性学习笔记。保留关键时间戳、术语、因果关系、"
                    "例子和结论，使用书面语，不要加入材料外内容。\n\n"
                    f"内容来源：{source}\n\n{transcript_text}"
                ),
            },
        ]

    def _merge_note_messages(
        self,
        video: VideoMeta,
        source: str,
        partial_notes: str,
        ocr_text: str,
    ) -> list[dict[str, str]]:
        return [
            self._system_message(),
            {
                "role": "user",
                "content": (
                    "请把以下阶段性笔记合并为一份完整学习笔记。必须使用 Markdown，"
                    "必须包含且仅以这些二级标题组织主体内容：\n"
                    "## 视频摘要\n## 核心知识点\n## 详细时间线内容\n## 重点提炼\n\n"
                    "详细时间线必须带时间戳，语言必须书面化，删除口语填充词，不要重复堆叠，"
                    "不要输出寒暄、确认语或“好的”等开场白。\n\n"
                    f"视频标题：{video.title}\nBV号：{video.bvid}\n内容来源：{source}\n\n"
                    f"阶段性笔记：\n{partial_notes}\n\n"
                    f"OCR 板书/PPT 文本（可能为空）：\n{ocr_text or '无'}"
                ),
            },
        ]

    def _summary_messages(self, course_title: str, notes_text: str) -> list[dict[str, str]]:
        return [
            self._system_message(),
            {
                "role": "user",
                "content": (
                    f"请基于课程《{course_title}》的全部视频笔记生成 FULL_SUMMARY.md。"
                    "报告必须包含：课程总览、跨视频知识点关联、推荐学习路线图、常见考点、"
                    "复习建议。使用 Markdown，书面语表达，不要编造未在笔记中出现的内容，"
                    "不要输出寒暄、确认语或“好的”等开场白。\n\n"
                    f"{notes_text}"
                ),
            },
        ]

    @staticmethod
    def _system_message() -> dict[str, str]:
        return {
            "role": "system",
            "content": (
                "你是一名严谨的中文课程助教，擅长把视频字幕、ASR 和 OCR 材料整理为"
                "结构化学习笔记。你只依据用户提供的材料作答，语言清晰、书面、无口语填充词。"
            ),
        }

    @staticmethod
    def _format_segments(segments: list[TranscriptSegment]) -> str:
        return "\n".join(
            f"[{format_timestamp(seg.start)} - {format_timestamp(seg.end)}] {seg.text}"
            for seg in segments
            if seg.text.strip()
        )

    @staticmethod
    def _format_ocr(items: list[OCRItem]) -> str:
        return "\n".join(
            f"[{format_timestamp(item.timestamp)}] {item.text}" for item in items if item.text.strip()
        )

    def _ensure_contract(self, video: VideoMeta, source: str, note: str) -> str:
        source_line = f"[来源: {source}]"
        body = note.strip()
        if source_line not in body:
            body = f"{source_line}\n\n{body}"
        if not body.startswith("# "):
            body = f"# {video.title}\n\n{body}"
        body = self._remove_preamble_before_sections(body)
        missing = [section for section in REQUIRED_SECTIONS if f"## {section}" not in body]
        if not missing:
            return body

        fallback_summary = body[:1200]
        timeline = "\n".join(
            line for line in body.splitlines() if line.strip().startswith("[")
        )
        if not timeline:
            timeline = "- 原始模型输出未提供可提取时间线，请检查上方内容。"
        return (
            f"# {video.title}\n\n"
            f"{source_line}\n\n"
            "## 视频摘要\n"
            f"{fallback_summary}\n\n"
            "## 核心知识点\n"
            "- 模型输出未严格遵循章节格式，已保留原始要点，请人工复核。\n\n"
            "## 详细时间线内容\n"
            f"{timeline}\n\n"
            "## 重点提炼\n"
            "- 建议结合原字幕与本笔记再次核对重点。"
        )

    @staticmethod
    def _remove_preamble_before_sections(body: str) -> str:
        marker = "## 视频摘要"
        if marker not in body:
            return body
        head, rest = body.split(marker, 1)
        kept_lines: list[str] = []
        for line in head.splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("# ") or stripped.startswith("[来源:"):
                kept_lines.append(line)
        cleaned_head = "\n".join(kept_lines).strip()
        return f"{cleaned_head}\n\n{marker}{rest}".strip()

    @staticmethod
    def _remove_summary_preamble(body: str) -> str:
        text = body.strip()
        first_h1 = text.find("# ")
        first_h2 = text.find("## ")
        candidates = [idx for idx in [first_h1, first_h2] if idx >= 0]
        if not candidates:
            return text
        return text[min(candidates):].strip()
