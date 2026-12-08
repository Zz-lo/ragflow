#
#  Copyright 2025 The InfiniFlow Authors. All Rights Reserved.
#
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.
#
"""Adapter for MinerU 4.x ``file-parse-server``.

MinerU 4.x dropped the legacy synchronous ``POST /file_parse`` contract and
only ships the async ``/v1/tasks`` API.  The official wrapper
``mineru-kit file-parse-server`` exposes a single-file synchronous endpoint
``POST /v1/file_parse`` that returns a ZIP containing ``markdown.md``,
``middle_json.json``, ``structured_content.json`` and ``images/``.

The worker (``MinerUParser._read_output``) still expects the MinerU <4 layout:
``<stem>_content_list.json`` plus relative image paths.  This module bridges
the two: it calls the wrapper and rewrites the ZIP into that layout.
"""

import io
import json
import logging
import os
import re
import time
import zipfile
from pathlib import Path

import requests

MIDDLE_JSON = "middle_json.json"
STRUCTURED_JSON = "structured_content.json"
MARKDOWN_MD = "markdown.md"

TEXT_TYPES = {"text", "title", "paragraph", "paragraph_title", "doc_title",
              "list", "list_item", "code", "caption"}
SKIP_TYPES = {"header", "footer", "page_number", "discarded",
              "page_header", "page_footer", "page_footnote", "aside_text", "footnote"}


class MinerUFileParseClient:
    """Minimal client for ``mineru-kit file-parse-server``."""

    def __init__(self, api_base: str, timeout: int = 1800, logger: logging.Logger | None = None):
        self.api_base = (api_base or "").rstrip("/")
        if not self.api_base:
            raise ValueError("[MinerU] v4 api base is empty")
        self.timeout = timeout
        self.logger = logger or logging.getLogger(__name__)

    def fetch_zip(self, pdf_path: str | Path) -> bytes:
        url = f"{self.api_base}/v1/file_parse"
        # Leave a margin for upload/download inside RAGFlow's own 1800s budget.
        wait_timeout = max(60, self.timeout - 180)
        self.logger.info(f"[MinerU] invoke api: {url} mode=v4 wait_timeout={wait_timeout}")
        started = time.time()
        try:
            with open(pdf_path, "rb") as fh:
                resp = requests.post(
                    url,
                    files={"file": (Path(pdf_path).name, fh, "application/pdf")},
                    data={"output_formats": "default", "wait_timeout": str(wait_timeout)},
                    timeout=self.timeout,
                )
        except requests.RequestException as exc:
            raise RuntimeError(f"[MinerU] v4 api failed: {exc}")

        ctype = resp.headers.get("Content-Type", "")
        if resp.status_code == 200 and ctype.startswith("application/zip"):
            self.logger.info(f"[MinerU] v4 zip received: {len(resp.content)} bytes, {time.time() - started:.1f}s")
            return resp.content
        if resp.status_code in (200, 202):
            try:
                info = resp.json()
            except ValueError:
                raise RuntimeError(f"[MinerU] v4 api returned non-JSON: {resp.text[:400]}")
            return self._poll_result(info, started)
        raise RuntimeError(f"[MinerU] v4 api HTTP {resp.status_code}: {resp.text[:400]}")

    def _poll_result(self, info: dict, started: float) -> bytes:
        status_url = info.get("status_url")
        if not status_url:
            raise RuntimeError(f"[MinerU] v4 api missing status_url: {info}")
        deadline = started + self.timeout
        last_status = info.get("status")
        while time.time() < deadline:
            time.sleep(2)
            try:
                resp = requests.get(status_url, timeout=60)
                data = resp.json()
            except (requests.RequestException, ValueError) as exc:
                self.logger.warning(f"[MinerU] v4 status poll failed: {exc}")
                continue
            last_status = data.get("status")
            if last_status == "completed":
                remaining = max(120, int(deadline - time.time()))
                resp = requests.get(data.get("result_url") or "", timeout=remaining)
                if resp.status_code == 200 and resp.headers.get("Content-Type", "").startswith("application/zip"):
                    self.logger.info(f"[MinerU] v4 zip received: {len(resp.content)} bytes, {time.time() - started:.1f}s")
                    return resp.content
                raise RuntimeError(f"[MinerU] v4 result download failed HTTP {resp.status_code}: {resp.text[:300]}")
            if last_status in ("failed", "canceled", "submission_unknown"):
                raise RuntimeError(f"[MinerU] v4 task {last_status}: {data.get('error')}")
        raise RuntimeError(f"[MinerU] v4 wait timeout, last status={last_status}")


def adapt_zip_for_ragflow(zip_bytes: bytes, stem: str, dest_dir: str | Path,
                          logger: logging.Logger | None = None) -> Path:
    """Rewrite a 4.x result ZIP into the MinerU <4 layout under ``dest_dir``."""
    log = logger or logging.getLogger(__name__)
    members = _unzip_members(zip_bytes, log)
    middle_doc = _load_json(member_bytes(members, MIDDLE_JSON))
    structured_doc = _load_json(member_bytes(members, STRUCTURED_JSON))
    doc = middle_doc or structured_doc
    if not doc:
        raise RuntimeError("[MinerU] v4 zip missing middle_json.json and structured_content.json")

    content_list = _build_content_list(doc, log)
    if not content_list:
        raise RuntimeError("[MinerU] v4 zip produced an empty content_list")
    _normalize_img_paths(content_list, members, log)

    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    with open(dest / f"{stem}_content_list.json", "w", encoding="utf-8") as f:
        json.dump(content_list, f, ensure_ascii=False)
    if middle_doc is not None:
        with open(dest / f"{stem}_middle.json", "w", encoding="utf-8") as f:
            json.dump(middle_doc, f, ensure_ascii=False)
    markdown = member_bytes(members, MARKDOWN_MD)
    if markdown is not None:
        with open(dest / f"{stem}.md", "wb") as f:
            f.write(markdown)
    for name, data in members.items():
        if name.startswith(("images/", "image/")):
            target = dest / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with open(target, "wb") as f:
                f.write(data)

    counts = {}
    for item in content_list:
        counts[item.get("type")] = counts.get(item.get("type"), 0) + 1
    text_chars = sum(len(item.get("text") or "") for item in content_list
                     if item.get("type") in ("text", "equation"))
    log.info(f"[MinerU] v4 content_list: blocks={len(content_list)} types={counts} text_chars={text_chars}")
    return dest


def _unzip_members(zip_bytes: bytes, log: logging.Logger) -> dict[str, bytes]:
    members: dict[str, bytes] = {}
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            name = info.filename.replace("\\", "/")
            if name.startswith("./"):
                name = name[2:]
            parts = [p for p in name.split("/") if p not in ("", ".")]
            if not parts or any(p == ".." for p in parts) or re.match(r"^[A-Za-z]:", parts[0]) or name.startswith("/"):
                log.warning(f"[MinerU] v4 zip skip unsafe member: {info.filename}")
                continue
            members["/".join(parts)] = zf.read(info)
    return members


def member_bytes(members: dict[str, bytes], basename: str) -> bytes | None:
    low = basename.lower()
    for name, data in members.items():
        if name.lower() == low or name.lower().endswith("/" + low):
            return data
    return None


def _load_json(data: bytes | None) -> dict | None:
    if not data:
        return None
    try:
        doc = json.loads(data)
    except ValueError:
        return None
    return doc if isinstance(doc, dict) else None


def _build_content_list(doc: dict, log: logging.Logger) -> list[dict]:
    items: list[dict] = []
    pages = doc.get("pages") or []
    skipped = {}
    for page_idx, page in enumerate(pages):
        page_no = page.get("page_idx", page_idx)
        for blk in page.get("blocks") or []:
            kind = str(blk.get("type", "")).lower()
            item = {"page_idx": page_no}
            if blk.get("bbox"):
                item["bbox"] = blk["bbox"]
            if kind in TEXT_TYPES:
                item["type"] = "text"
                item["text"] = _block_text(blk)
            elif kind == "equation":
                item["type"] = "equation"
                item["text"] = _block_text(blk)
            elif kind == "image":
                item["type"] = "image"
                item["img_path"] = _find_str(blk, "img_path")
                item["image_caption"] = _caption_list(blk, "captions") or _caption_list(blk, "image_caption")
                item["image_footnote"] = []
            elif kind == "table":
                item["type"] = "table"
                item["table_body"] = (_find_str(blk, "table_body") or _find_str(blk, "html")
                                      or _find_html(blk.get("content")))
                item["table_caption"] = _caption_list(blk, "captions") or _caption_list(blk, "table_caption")
                item["table_footnote"] = []
                img_path = _find_str(blk, "img_path")
                if img_path:
                    item["img_path"] = img_path
            elif kind == "chart":
                item["type"] = "image"
                item["img_path"] = _find_str(blk, "img_path")
                item["image_caption"] = _caption_list(blk, "captions")
                item["image_footnote"] = []
            elif kind in SKIP_TYPES:
                item["type"] = kind
            else:
                text = _block_text(blk)
                if not text:
                    skipped[kind] = skipped.get(kind, 0) + 1
                    continue
                item["type"] = "text"
                item["text"] = text
            items.append(item)
    if skipped:
        log.info(f"[MinerU] v4 skipped blocks without text: {skipped}")
    return items


def _caption_list(blk: dict, key: str) -> list[str]:
    value = blk.get(key)
    if isinstance(value, list):
        return [str(v) for v in value if isinstance(v, str) and v.strip()]
    return []


def _block_text(blk: dict) -> str:
    parts: list[str] = []
    _walk_text(blk.get("content", blk.get("text", "")), parts)
    return "".join(parts).strip()


def _walk_text(node, out: list[str]) -> None:
    if isinstance(node, str):
        out.append(node)
    elif isinstance(node, dict):
        if node.get("type") in ("image", "image_ref", "inline_image", "equation_ref"):
            return
        for key in ("content", "text"):
            if key in node:
                _walk_text(node[key], out)
                return
        for value in node.values():
            _walk_text(value, out)
    elif isinstance(node, list):
        for item in node:
            _walk_text(item, out)


def _find_str(node, key: str) -> str:
    if isinstance(node, dict):
        value = node.get(key)
        if isinstance(value, str) and value:
            return value
        for value in node.values():
            found = _find_str(value, key)
            if found:
                return found
    elif isinstance(node, list):
        for value in node:
            found = _find_str(value, key)
            if found:
                return found
    return ""


def _find_html(node) -> str:
    if isinstance(node, str):
        text = node.strip()
        return text if text.startswith("<") and ">" in text else ""
    if isinstance(node, dict):
        for value in node.values():
            found = _find_html(value)
            if found:
                return found
    elif isinstance(node, list):
        for value in node:
            found = _find_html(value)
            if found:
                return found
    return ""


def _normalize_img_paths(content_list: list[dict], members: dict[str, bytes],
                         log: logging.Logger) -> None:
    available = {name for name in members if name.startswith(("images/", "image/"))}
    for item in content_list:
        for key in ("img_path", "table_img_path", "equation_img_path"):
            value = item.get(key)
            if not value or not isinstance(value, str):
                continue
            value = value.replace("\\", "/")
            if value.startswith("./"):
                value = value[2:]
            if os.path.isabs(value):
                base = os.path.basename(value)
                candidate = "images/" + base
                value = candidate if candidate in available else value
            item[key] = value
            if value not in available:
                log.warning(f"[MinerU] v4 content_list references missing image: {value}")
