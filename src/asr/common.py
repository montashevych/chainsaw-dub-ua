from __future__ import annotations

from src.models import Segment

SR_16K = 16000


def _is_cjk_join(left: str, right: str) -> bool:
    if not left or not right:
        return False
    ch = left.rstrip()[-1]
    return (
        "\u3040" <= ch <= "\u30ff"
        or "\u4e00" <= ch <= "\u9fff"
        or "\u0e00" <= ch <= "\u0e7f"
    )


def _merge_short_segments(segments: list[Segment]) -> list[Segment]:
    """Merge very short adjacent utterances inside the same turn so TTS sounds cohesive."""
    if not segments:
        return []

    merged: list[Segment] = [segments[0]]
    for seg in segments[1:]:
        prev = merged[-1]
        gap = seg.start - prev.end
        combined_duration = seg.end - prev.start
        prev_ends_sentence = prev.text.rstrip().endswith((".", "!", "?", "。", "！", "？", "…"))

        if (
            gap < 0.30
            and combined_duration <= 8.5
            and (not prev_ends_sentence or (prev.duration < 0.7 and gap < 0.15))
            and len(prev.text) + len(seg.text) < 150
        ):
            sep = "" if _is_cjk_join(prev.text, seg.text) else " "
            prev.end = seg.end
            prev.text = f"{prev.text.rstrip()}{sep}{seg.text.lstrip()}".strip()
        else:
            merged.append(seg)

    for idx, seg in enumerate(merged, start=1):
        seg.id = idx
    return merged
