"""Fit a request to a model server's limit on images per request.

Vertex serves Gemma 4 26B with at most 4 images in a request and answers a
fifth with a 400. The mesh review sends its figures plus those its own checks
draw, so about half its reviews of a cavity study failed
(gemma4_test_20261224). The limit is read from the server's refusal, not
listed here per model; from then on the earliest images of a request are tiled
into one picture, so every image is still seen.
"""
from __future__ import annotations

import base64
import io
import math
from typing import Any, Dict, List, Optional, Tuple

_LIMITS: Dict[str, int] = {}  # model name -> images one request may hold
_TILE = 900                   # px, longest side of one tile


def limit_in_error(exc: BaseException) -> Optional[int]:
    """N from "Expected a maximum of N images ...", or None for another error."""
    _, found, rest = str(exc).partition("maximum of ")
    words = rest.split()
    if found and len(words) > 1 and words[0].isdigit() and words[1].startswith("image") and int(words[0]) > 0:
        return int(words[0])
    return None


def _image_bytes(block: Any) -> Optional[bytes]:
    if not isinstance(block, dict) or block.get("type") != "image_url":
        return None
    url = block.get("image_url")
    url = url.get("url", "") if isinstance(url, dict) else url
    if not isinstance(url, str) or not url.startswith("data:") or "base64," not in url:
        return None
    return base64.b64decode(url.split("base64,", 1)[1])


def _tiled(pictures: List[bytes]) -> str:
    from PIL import Image, ImageDraw

    tiles = []
    for raw in pictures:
        im = Image.open(io.BytesIO(raw)).convert("RGB")
        im.thumbnail((_TILE, _TILE))
        tiles.append(im)
    cols = math.ceil(math.sqrt(len(tiles)))
    w, h = max(t.width for t in tiles), max(t.height for t in tiles) + 24
    sheet = Image.new("RGB", (cols * w, math.ceil(len(tiles) / cols) * h), "white")
    draw = ImageDraw.Draw(sheet)
    for i, t in enumerate(tiles):
        x, y = (i % cols) * w, (i // cols) * h
        draw.text((x + 6, y + 6), f"picture {i + 1}", fill="black")
        sheet.paste(t, (x, y + 24))
    buf = io.BytesIO()
    sheet.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def fit_images(messages: List[Any], limit: int) -> List[Any]:
    """``messages`` with at most ``limit`` images; the originals are not changed."""
    found: List[Tuple[int, int, bytes]] = []
    for i, m in enumerate(messages):
        content = getattr(m, "content", None)
        for k, block in enumerate(content if isinstance(content, list) else []):
            raw = _image_bytes(block)
            if raw is not None:
                found.append((i, k, raw))
    if len(found) <= limit:
        return messages
    group = found[: len(found) - limit + 1]
    replace: Dict[Tuple[int, int], List[dict]] = {}
    for n, (i, k, _) in enumerate(group):
        replace[(i, k)] = [{"type": "text", "text": f"(this is picture {n + 1} of the tiled sheet)"}]
    first = group[0][:2]
    replace[first] = [{"type": "text", "text": (
        f"(The next image is a sheet of {len(group)} pictures, numbered left to right, top to bottom. "
        "The figure named just above is picture 1.)")},
        {"type": "image_url", "image_url": {"url": _tiled([raw for _, _, raw in group])}}]
    out = []
    for i, m in enumerate(messages):
        if any(i == a for a, _ in replace):
            content: List[Any] = []
            for k, block in enumerate(m.content):
                content.extend(replace.get((i, k), [block]))
            m = m.model_copy(update={"content": content})
        out.append(m)
    return out


_CLASSES: Dict[type, type] = {}


def with_image_limit(cls: type) -> type:
    """``cls`` (a chat model) that fits its requests to the server's image limit."""
    if cls not in _CLASSES:
        class _Fitted(cls):  # type: ignore[misc, valid-type]
            def _limit_key(self) -> str:
                return str(getattr(self, "model", "") or getattr(self, "model_name", ""))

            def _fit(self, messages: List[Any]) -> List[Any]:
                limit = _LIMITS.get(self._limit_key())
                return fit_images(messages, limit) if limit else messages

            def _learned(self, exc: BaseException) -> bool:
                """Whether ``exc`` is an image-limit refusal not yet allowed for."""
                limit = limit_in_error(exc)
                if limit is None or _LIMITS.get(self._limit_key()) == limit:
                    return False
                _LIMITS[self._limit_key()] = limit
                return True

            def _generate(self, messages, *args, **kwargs):
                try:
                    return super()._generate(self._fit(messages), *args, **kwargs)
                except Exception as exc:  # noqa: BLE001
                    if not self._learned(exc):
                        raise
                return super()._generate(self._fit(messages), *args, **kwargs)

            def _stream(self, messages, *args, **kwargs):
                started = False
                try:
                    for chunk in super()._stream(self._fit(messages), *args, **kwargs):
                        started = True
                        yield chunk
                    return
                except Exception as exc:  # noqa: BLE001
                    if started or not self._learned(exc):
                        raise
                yield from super()._stream(self._fit(messages), *args, **kwargs)

        _Fitted.__name__ = _Fitted.__qualname__ = cls.__name__
        _CLASSES[cls] = _Fitted
    return _CLASSES[cls]
