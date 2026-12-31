"""Adapt validated Responses content to the format expected by mistral-common."""

import hashlib
import re


def wire_name(namespace, name):
    value = f"{namespace}__{name}"
    if re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", value):
        return value
    suffix = hashlib.sha256(value.encode()).hexdigest()[:20]
    return re.sub("[^a-zA-Z0-9_-]", "_", value[:41]) + "_" + suffix


def mistral_parts(messages):
    out = []
    for message in messages:
        content = message.get("content")
        if content is None or isinstance(content, str):
            out.append(message)
            continue
        parts = []
        for item in content:
            p = (
                item.model_dump(exclude_none=True)
                if hasattr(item, "model_dump")
                else item
            )
            if p.get("type") in ("input_text", "output_text"):
                p = {"type": "text", "text": p["text"]}
            elif p.get("type") == "input_image":
                url = p.get("image_url")
                if not isinstance(url, str) or not url.startswith("data:image/"):
                    raise ValueError("Inline image data required")
                p = {"type": "image_url", "image_url": {"url": url}}
            parts.append(p)
        if all(p.get("type") == "text" for p in parts):
            parts = "".join(p["text"] for p in parts)
        out.append({**message, "content": parts})
    return out
