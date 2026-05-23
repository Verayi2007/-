from __future__ import annotations

import json
from html import unescape
from xml.etree import ElementTree

from bilibili_client import BilibiliClient
from utils import Transcript, TranscriptSegment, clean_oral_fillers


class SubtitleExtractor:
    def __init__(self, client: BilibiliClient):
        self.client = client

    def extract(self, bvid: str, cid: int) -> Transcript | None:
        player_info = self.client.get_player_info(bvid, cid)
        subtitle_info = player_info.get("subtitle") or {}
        subtitles = subtitle_info.get("subtitles") or []
        if not subtitles:
            return None

        selected = self._select_subtitle(subtitles)
        subtitle_url = selected.get("subtitle_url") or selected.get("url")
        if not subtitle_url:
            return None
        if subtitle_url.startswith("//"):
            subtitle_url = f"https:{subtitle_url}"

        raw_text = self.client.fetch_text_url(subtitle_url)
        body = self._parse_subtitle_payload(raw_text)
        segments: list[TranscriptSegment] = []
        for item in body:
            text = clean_oral_fillers(unescape(str(item.get("content") or "")))
            if not text:
                continue
            start = float(item.get("from") or item.get("start") or 0)
            end = float(item.get("to") or item.get("end") or start)
            segments.append(TranscriptSegment(start=start, end=end, text=text))

        if not segments:
            return None
        source = "B站官方 AI 字幕"
        lan_doc = str(selected.get("lan_doc") or selected.get("lan") or "")
        if lan_doc and "AI" not in lan_doc.upper():
            source = f"B站官方字幕 ({lan_doc})"
        return Transcript(segments=segments, source=source)

    @staticmethod
    def _select_subtitle(subtitles: list[dict]) -> dict:
        def score(item: dict) -> tuple[int, int, int]:
            lan = str(item.get("lan") or "").lower()
            lan_doc = str(item.get("lan_doc") or "").lower()
            is_zh = int(any(key in lan or key in lan_doc for key in ["zh", "中文", "chinese"]))
            is_ai = int("ai" in lan_doc or item.get("ai_type") is not None)
            return (is_zh, is_ai, -subtitles.index(item))

        return max(subtitles, key=score)

    @staticmethod
    def _parse_subtitle_payload(raw_text: str) -> list[dict]:
        try:
            payload = json.loads(raw_text)
            return payload.get("body") or []
        except json.JSONDecodeError:
            return SubtitleExtractor._parse_xml_subtitle(raw_text)

    @staticmethod
    def _parse_xml_subtitle(raw_text: str) -> list[dict]:
        try:
            root = ElementTree.fromstring(raw_text)
        except ElementTree.ParseError:
            return []

        items: list[dict] = []
        for node in root.findall(".//text"):
            start = float(node.attrib.get("start") or node.attrib.get("from") or 0)
            duration = float(node.attrib.get("dur") or node.attrib.get("duration") or 0)
            items.append(
                {
                    "from": start,
                    "to": start + duration,
                    "content": "".join(node.itertext()),
                }
            )

        for node in root.findall(".//d"):
            p_attr = node.attrib.get("p", "")
            parts = p_attr.split(",")
            try:
                start = float(parts[0]) if parts else 0.0
            except ValueError:
                start = 0.0
            items.append(
                {
                    "from": start,
                    "to": start,
                    "content": "".join(node.itertext()),
                }
            )
        return items
