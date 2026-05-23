from __future__ import annotations

import re
import time
from urllib.parse import parse_qs, urlparse

import requests

from utils import (
    BilibiliPermissionError,
    CollectionInfo,
    VideoMeta,
    build_bilibili_cookie_header,
    parse_int,
    retry_call,
)


class BilibiliClient:
    API_BASE = "https://api.bilibili.com"

    def __init__(self, config: dict):
        self.config = config
        self.timeout = float(config.get("request_timeout_seconds", 20))
        self.interval = float(config.get("bilibili_request_interval_seconds", 2.0))
        retry_cfg = config.get("retry", {})
        self.max_attempts = int(retry_cfg.get("max_attempts", 4))
        self.base_delay = float(retry_cfg.get("base_delay_seconds", 1.5))
        self.max_delay = float(retry_cfg.get("max_delay_seconds", 30))
        self._last_request_at = 0.0
        self.session = requests.Session()
        self.session.trust_env = bool(config.get("bilibili_trust_env_proxy", False))
        self.session.headers.update(
            {
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/124.0 Safari/537.36"
                ),
                "Referer": "https://www.bilibili.com/",
                "Accept": "application/json, text/plain, */*",
            }
        )
        cookie_header = build_bilibili_cookie_header()
        if cookie_header:
            self.session.headers["Cookie"] = cookie_header

    def get_collection_info(self, url: str) -> CollectionInfo:
        parsed = urlparse(url)
        query = parse_qs(parsed.query)
        path = parsed.path

        cheese_match = re.search(r"/cheese/play/ss(\d+)", url)
        if cheese_match:
            return self._get_cheese_season(url, season_id=cheese_match.group(1))
        if "season_id" in query and ("pugv" in path or "cheese" in path):
            return self._get_cheese_season(url, season_id=query["season_id"][0])

        mid_match = re.search(r"/space\.bilibili\.com/(\d+)", url)
        sid = (query.get("sid") or query.get("season_id") or [None])[0]
        if mid_match and sid and "collectiondetail" in path:
            return self._get_space_collection(url, mid_match.group(1), sid)

        list_match = re.search(r"/space\.bilibili\.com/(\d+)/lists/(\d+)", url)
        if list_match:
            list_type = (query.get("type") or ["season"])[0]
            if list_type == "series":
                return self._get_space_series(url, list_match.group(1), list_match.group(2))
            return self._get_space_collection(url, list_match.group(1), list_match.group(2))

        bvid = self.extract_bvid(url)
        if bvid:
            return self._get_single_video_collection(url, bvid, query)

        raise ValueError(
            "暂不支持该 URL。请提供 B 站合集、课堂 ss 链接，或单个 BV 视频链接。"
        )

    def get_video_detail(self, bvid: str, preferred_cid: int | None = None) -> VideoMeta:
        data = self._get_json(f"{self.API_BASE}/x/web-interface/view", params={"bvid": bvid})
        item = data["data"]
        pages = item.get("pages") or []
        selected = None
        if preferred_cid:
            selected = next((p for p in pages if parse_int(p.get("cid")) == preferred_cid), None)
        selected = selected or (pages[0] if pages else {})
        page_title = selected.get("part") or item.get("title") or bvid
        title = item.get("title") or page_title
        if len(pages) > 1 and page_title and page_title != title:
            title = f"{title} - {page_title}"
        return VideoMeta(
            bvid=bvid,
            title=title,
            duration=parse_int(selected.get("duration"), parse_int(item.get("duration"))),
            cid=parse_int(selected.get("cid"), preferred_cid),
            aid=parse_int(item.get("aid")),
            page=parse_int(selected.get("page")),
            url=f"https://www.bilibili.com/video/{bvid}",
        )

    def get_player_info(self, bvid: str, cid: int) -> dict:
        return self._get_json(
            f"{self.API_BASE}/x/player/v2",
            params={"bvid": bvid, "cid": cid},
        )["data"]

    def fetch_json_url(self, url: str) -> dict:
        return self._get_json(url)

    def fetch_text_url(self, url: str) -> str:
        def _request() -> str:
            self._respect_rate_limit()
            response = self.session.get(url, timeout=self.timeout)
            response.raise_for_status()
            return response.text

        try:
            return retry_call(
                _request,
                max_attempts=self.max_attempts,
                base_delay=self.base_delay,
                max_delay=self.max_delay,
                retry_exceptions=(requests.RequestException,),
            )
        except requests.RequestException as exc:
            raise RuntimeError(f"B站字幕请求失败: {exc}") from exc

    def _get_single_video_collection(
        self,
        source_url: str,
        bvid: str,
        query: dict[str, list[str]],
    ) -> CollectionInfo:
        data = self._get_json(f"{self.API_BASE}/x/web-interface/view", params={"bvid": bvid})
        item = data["data"]
        title = item.get("title") or bvid
        pages = item.get("pages") or []
        selected_page = parse_int((query.get("p") or [None])[0])
        videos: list[VideoMeta] = []

        for page in pages or [{}]:
            page_number = parse_int(page.get("page"))
            if selected_page and page_number != selected_page:
                continue
            page_title = page.get("part") or title
            final_title = title
            if len(pages) > 1 and page_title != title:
                final_title = f"{title} - {page_title}"
            videos.append(
                VideoMeta(
                    bvid=bvid,
                    title=final_title,
                    duration=parse_int(page.get("duration"), parse_int(item.get("duration"))),
                    cid=parse_int(page.get("cid")),
                    aid=parse_int(item.get("aid")),
                    page=page_number,
                    url=f"https://www.bilibili.com/video/{bvid}"
                    + (f"?p={page_number}" if page_number else ""),
                )
            )

        return CollectionInfo(title=title, videos=videos, source_url=source_url)

    def _get_space_collection(self, source_url: str, mid: str, season_id: str) -> CollectionInfo:
        videos: list[VideoMeta] = []
        title = f"collection_{season_id}"
        page_num = 1
        page_size = 100

        while True:
            payload = self._get_json(
                f"{self.API_BASE}/x/polymer/web-space/seasons_archives_list",
                params={
                    "mid": mid,
                    "season_id": season_id,
                    "page_num": page_num,
                    "page_size": page_size,
                },
            )
            data = payload.get("data") or {}
            meta = data.get("meta") or {}
            title = meta.get("name") or meta.get("title") or title
            archives = data.get("archives") or []
            for item in archives:
                bvid = item.get("bvid") or item.get("bvid_str")
                if not bvid:
                    continue
                videos.append(
                    VideoMeta(
                        bvid=bvid,
                        title=item.get("title") or bvid,
                        duration=parse_int(item.get("duration")),
                        cid=parse_int(item.get("cid"), parse_int(item.get("first_cid"))),
                        aid=parse_int(item.get("aid")),
                        url=f"https://www.bilibili.com/video/{bvid}",
                    )
                )

            page = data.get("page") or {}
            total = parse_int(page.get("total"))
            if not archives or (total is not None and len(videos) >= total):
                break
            page_num += 1

        if not videos:
            raise ValueError("合集接口未返回视频。请确认 URL、Cookie 权限或合集是否公开。")
        return CollectionInfo(title=title, videos=videos, source_url=source_url)

    def _get_space_series(self, source_url: str, mid: str, series_id: str) -> CollectionInfo:
        videos: list[VideoMeta] = []
        title = f"series_{series_id}"
        pn = 1
        ps = 100

        while True:
            payload = self._get_json(
                f"{self.API_BASE}/x/series/archives",
                params={
                    "mid": mid,
                    "series_id": series_id,
                    "pn": pn,
                    "ps": ps,
                    "only_normal": "true",
                    "sort": "asc",
                },
            )
            data = payload.get("data") or {}
            meta = data.get("meta") or {}
            title = meta.get("name") or meta.get("title") or title
            archives = data.get("archives") or []
            for item in archives:
                bvid = item.get("bvid")
                if not bvid:
                    continue
                videos.append(
                    VideoMeta(
                        bvid=bvid,
                        title=item.get("title") or bvid,
                        duration=parse_int(item.get("duration")),
                        aid=parse_int(item.get("aid")),
                        url=f"https://www.bilibili.com/video/{bvid}",
                    )
                )
            page = data.get("page") or {}
            total = parse_int(page.get("total"))
            if not archives or (total is not None and len(videos) >= total):
                break
            pn += 1

        if not videos:
            raise ValueError("系列接口未返回视频。请确认 URL、Cookie 权限或系列是否公开。")
        return CollectionInfo(title=title, videos=videos, source_url=source_url)

    def _get_cheese_season(self, source_url: str, season_id: str) -> CollectionInfo:
        payload = self._get_json(
            f"{self.API_BASE}/pugv/view/web/season",
            params={"season_id": season_id},
            permission_hint=True,
        )
        data = payload.get("data") or {}
        title = data.get("title") or data.get("season_title") or f"cheese_{season_id}"
        episodes = data.get("episodes") or data.get("ep_list") or []
        videos: list[VideoMeta] = []

        for episode in episodes:
            bvid = episode.get("bvid") or self.extract_bvid(str(episode.get("share_url") or ""))
            if not bvid:
                aid = parse_int(episode.get("aid"))
                if aid:
                    bvid = self._aid_to_bvid(aid)
            if not bvid:
                continue
            duration = parse_int(episode.get("duration"))
            if duration and duration > 24 * 3600:
                duration = duration // 1000
            videos.append(
                VideoMeta(
                    bvid=bvid,
                    title=episode.get("title") or episode.get("long_title") or bvid,
                    duration=duration,
                    cid=parse_int(episode.get("cid")),
                    aid=parse_int(episode.get("aid")),
                    page=1,
                    url=f"https://www.bilibili.com/video/{bvid}",
                )
            )

        if not videos:
            raise BilibiliPermissionError(
                "未能读取 B站课堂课时列表。若这是付费课程，请确认 Cookie 对应账号已购买，"
                "并设置 BILIBILI_SESSDATA、BILIBILI_BUVID3、BILIBILI_BILI_JCT。"
            )
        return CollectionInfo(title=title, videos=videos, source_url=source_url)

    def _aid_to_bvid(self, aid: int) -> str | None:
        payload = self._get_json(f"{self.API_BASE}/x/web-interface/view", params={"aid": aid})
        return (payload.get("data") or {}).get("bvid")

    def _get_json(
        self,
        url: str,
        *,
        params: dict | None = None,
        permission_hint: bool = False,
    ) -> dict:
        def _request() -> dict:
            self._respect_rate_limit()
            response = self.session.get(url, params=params, timeout=self.timeout)
            response.raise_for_status()
            payload = response.json()
            code = payload.get("code", 0)
            if code not in (0, None):
                message = payload.get("message") or payload.get("msg") or "未知错误"
                if permission_hint or code in {-403, -404, -101, -10403, 62002}:
                    raise BilibiliPermissionError(
                        f"B站接口拒绝访问（code={code}，message={message}）。"
                        "如果是付费课程，请确认 Cookie 账号已购买并且环境变量未过期。"
                    )
                raise RuntimeError(f"B站接口返回错误 code={code}: {message}")
            return payload

        try:
            return retry_call(
                _request,
                max_attempts=self.max_attempts,
                base_delay=self.base_delay,
                max_delay=self.max_delay,
                retry_exceptions=(requests.RequestException, RuntimeError),
                should_retry=lambda exc: not isinstance(exc, BilibiliPermissionError),
            )
        except requests.RequestException as exc:
            raise RuntimeError(f"B站 API 请求失败: {exc}") from exc

    def _respect_rate_limit(self) -> None:
        elapsed = time.monotonic() - self._last_request_at
        if self._last_request_at and elapsed < self.interval:
            time.sleep(self.interval - elapsed)
        self._last_request_at = time.monotonic()

    @staticmethod
    def extract_bvid(text: str) -> str | None:
        match = re.search(r"(BV[0-9A-Za-z]{10})", text)
        return match.group(1) if match else None
