"""Shared data contracts, config loader, and serialization helpers."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field

PACKAGE_ROOT = Path(__file__).resolve().parent.parent

QuestionType = Literal["single", "single_negated", "multi", "tf"]
ConfidenceLevel = Literal["high", "medium", "low"]


class ParsedQuestion(BaseModel):
    """Structured representation of an incoming competition question."""

    raw_question: str
    stem: str
    options: dict[str, str] = Field(default_factory=dict)
    type: QuestionType = "single"
    is_calc: bool = False
    has_negation_cue: bool = False
    has_compound_option: bool = False
    refs_mentioned: list[str] = Field(default_factory=list)


class Citation(BaseModel):
    """Textbook provenance attached to an answer."""

    chunk_id: str
    citation: str
    page_print: list[str] = Field(default_factory=list)
    page_pdf: list[int] = Field(default_factory=list)
    section: str = ""
    has_book_typo_note: bool = False
    typo_note: str = ""


class RetrievalResult(BaseModel):
    """Output of HybridRetriever.retrieve() passed into the reasoner."""

    context_text: str
    chunk_ids: list[str] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    has_book_typo_note: bool = False
    injected_cards: list[str] = Field(default_factory=list)
    context_tokens_est: int = 0


class AnswerResult(BaseModel):
    """Unified output contract consumed by CLI, REST API, UI, and evaluator."""

    answer: list[str] = Field(default_factory=list)
    question_type: QuestionType = "single"
    is_calc: bool = False
    reasoning: str = ""
    python_trace: str = ""
    calc_value: str | None = None
    citations: list[Citation] = Field(default_factory=list)
    evidence: str = ""
    confidence: ConfidenceLevel = "medium"
    latency_s: float = 0.0
    used_fallback: bool = False
    book_typo_notes: list[str] = Field(default_factory=list)


def serialize_question(question: str, options: dict[str, str] | list[str]) -> str:
    """Convert structured eval question+options into canonical raw text for AnswerEngine."""
    lines = [question.strip()]
    if isinstance(options, dict):
        for key, val in options.items():
            lines.append(f"{key}) {val}")
    else:
        labels = ["a", "b", "c", "d", "e", "f"]
        for i, val in enumerate(options):
            prefix = labels[i] if i < len(labels) else str(i + 1)
            lines.append(f"{prefix}) {val}")
    return "\n".join(lines)


def resolve_path(raw_path: str | Path, base_dir: Path = PACKAGE_ROOT) -> Path:
    """Resolve a relative config path against the ai4i_agent package root."""
    p = Path(raw_path)
    return p if p.is_absolute() else (base_dir / p).resolve()


def _detect_auto_profile() -> str:
    """Select 24gb_high when GPU >= 20 GiB VRAM, else 16gb_safe."""
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            if vram_gb >= 20.0:
                return "24gb_high"
    except Exception:
        pass
    return "16gb_safe"


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load config.yaml with environment overrides for Docker/offline runtime."""
    cfg_file = Path(config_path) if config_path else (PACKAGE_ROOT / "config.yaml")
    with cfg_file.open("r", encoding="utf-8") as f:
        cfg: dict[str, Any] = yaml.safe_load(f)

    paths = cfg.setdefault("paths", {})
    if env_data := os.environ.get("AI4I_DATA_DIR"):
        paths["data_dir"] = env_data
    if env_models := os.environ.get("AI4I_MODEL_DIR"):
        paths["models_dir"] = env_models

    for key in ("data_dir", "cards_dir", "index_dir", "models_dir"):
        if key in paths:
            paths[key] = str(resolve_path(paths[key], cfg_file.parent))

    active_profile = os.environ.get("MODEL_PROFILE") or cfg.get("default_profile", "16gb_safe")
    if active_profile == "auto":
        active_profile = _detect_auto_profile()
    if active_profile not in cfg.get("profiles", {}):
        raise ValueError(f"Unknown MODEL_PROFILE '{active_profile}' in {cfg_file}")
    cfg["active_profile_name"] = active_profile
    profile = dict(cfg["profiles"][active_profile])

    models_root = Path(paths["models_dir"])
    for mkey in ("llm_model_dir", "embed_model_dir", "rerank_model_dir"):
        if mkey in profile:
            raw = Path(profile[mkey])
            if not raw.is_absolute():
                # If AI4I_MODEL_DIR is overridden, anchor subdirs under it when prefixed with models/
                parts = raw.parts
                if parts and parts[0] == "models":
                    profile[mkey] = str((models_root / Path(*parts[1:])).resolve())
                else:
                    profile[mkey] = str(resolve_path(raw, cfg_file.parent))
    cfg["active_profile"] = profile
    return cfg
