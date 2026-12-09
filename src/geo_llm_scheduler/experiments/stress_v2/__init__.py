"""Dev-only v8 physics and engineering checks. No search or ranking."""

if not __debug__:
    raise RuntimeError("Stage 1/2 gate checks require assertions enabled")
