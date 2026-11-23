"""M3 artifact gate (design section 6)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class ValidationReport:
    ok: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def validate_artifacts(run_dir: str | Path, pool_size: int = 20, require_lm_stats: bool = True) -> ValidationReport:
    """Check: one prompt trace per question; exactly `pool_size` unique pool samples and
    one greedy sample per question; matching checkpoint / tokenizer / prompt_ids_sha1
    across all artifacts; finite logits over all E experts; LM stats present and aligned."""
    raise NotImplementedError("M3: artifact validation")
