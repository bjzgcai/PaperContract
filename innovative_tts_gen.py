#!/usr/bin/env python3
# Author: OpenAI Codex
"""
Standalone innovative TTS generation for Paper2Video.

Features:
- Structure-aware slide planning
- Pronunciation and terminology normalization
- Sentence-level chunking with pause control
- Backend routing across F5 and Fish Audio S2-Pro
- Continuity metadata for smoother multi-slide narration

This script reads the existing script.json format and writes per-slide wav files
plus a tts_plan.json manifest. It is designed to be compatible with the current
downstream pipeline, which expects {idx}.wav files.
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import re
import tempfile
import warnings
from dataclasses import dataclass
from io import BytesIO
from typing import Dict, List, Optional, Sequence, Tuple

import huggingface_hub
import numpy as np
import soundfile as sf
import torch
import whisperx
from f5_tts.api import F5TTS
from requests.exceptions import HTTPError

warnings.filterwarnings("ignore")

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_LEXICON_PATH = os.path.join(ROOT_DIR, "assets", "tts_pronunciation_lexicon.json")
DEFAULT_SPEAKER_EMBEDDING_MODEL = "speechbrain/spkrec-ecapa-voxceleb"
DEFAULT_HF_CACHE_HOME = os.path.expanduser("~/.cache/huggingface")
DEFAULT_SPEED_SIMILARITY_TOLERANCE = 0.015
DEFAULT_SPEED_PROBE_MAX_CHARS = 120
DEFAULT_SPEED_PROBE_DELTAS = (-0.03, 0.0, 0.03)
DEFAULT_WHISPERX_MODEL = "large-v2"
DEFAULT_FALLBACK_REF_TEXT = "This reference audio contains academic presentation speech."
SEGMENT_NAMES = ("front", "middle", "back")

ROLE_KEYWORDS = {
    "overview": {
        "overview", "introduction", "motivation", "background", "problem", "goal", "challenge",
        "pipeline", "framework", "agenda", "setup"
    },
    "method": {
        "approach", "architecture", "design", "algorithm", "module", "stage",
        "component", "training", "inference", "workflow", "encoder", "decoder"
    },
    "result": {
        "result", "results", "experiment", "evaluation", "benchmark", "performance", "accuracy",
        "ablation", "compare", "comparison", "table", "figure", "metric", "improvement", "gain"
    },
    "formula": {
        "equation", "formula", "objective", "loss", "theorem", "proof", "optimization",
        "constraint", "gradient", "derivative", "likelihood", "posterior"
    },
    "conclusion": {
        "conclusion", "summary", "future work", "takeaway", "discussion", "limitation",
        "limitations", "closing"
    },
}

# Motivation/problem-statement indicators that push toward overview
MOTIVATION_KEYWORDS = {
    "sparse", "noisy", "challenging", "lack", "limited", "need", "pressing",
    "difficult", "costly", "expensive", "inadequate", "insufficient", "gap",
}

# Result-indicator: verb + comparison word pattern boosts result score
_RESULT_VERB_RE = re.compile(
    r"\b(outperform|achiev|surpass|exceed|improv|demonstrat|show|obtain|reach)\w*\b"
)
_RESULT_CMP_RE = re.compile(r"\b(baseline|compared|versus|over|than|against)\b")

# Chapter-title → role mapping (checked before keyword scoring)
_CHAPTER_ROLE_PATTERNS: List[Tuple[re.Pattern, str]] = [
    (re.compile(r"\b(opening|introduction|overview|motivation|background|challenge|problem|related work|prerequisite)\b", re.I), "overview"),
    (re.compile(r"\b(method|approach|architecture|design|framework|model|system|algorithm|module|training|implementation)\b", re.I), "method"),
    (re.compile(r"\b(result|experiment|evaluation|ablation|benchmark|performance|comparison|analysis)\b", re.I), "result"),
    (re.compile(r"\b(equation|formula|objective|loss|theorem|proof|derivation)\b", re.I), "formula"),
    (re.compile(r"\b(conclusion|summary|future|discussion|limitation|closing|takeaway)\b", re.I), "conclusion"),
]

ROLE_PROFILES = {
    "overview": {"pause_ms": 180, "speed": 1.00, "s2_style": "[clear, confident, lecture-like]"},
    "method": {"pause_ms": 150, "speed": 0.98, "s2_style": "[steady, precise, technical]"},
    "result": {"pause_ms": 200, "speed": 1.00, "s2_style": "[engaged, emphasize the key result]"},
    "formula": {"pause_ms": 240, "speed": 0.95, "s2_style": "[slow, careful, highly articulate]"},
    "conclusion": {"pause_ms": 210, "speed": 0.99, "s2_style": "[confident, conclusive, slightly warm]"},
}

DEFAULT_AUTO_LEXICON = {
    "fig.": "figure",
    "sec.": "section",
    "eq.": "equation",
    "e.g.": "for example",
    "i.e.": "that is",
    "et al.": "et al",
}

UPPERCASE_TERM_RE = re.compile(r"\b[A-Z]{2,8}(?:-[A-Z0-9]{1,8})?\b")
SUBSCRIPT_RE = re.compile(r"\b([A-Za-z]+)_([A-Za-z0-9]+)\b")
SLASH_TERM_RE = re.compile(r"\b([A-Za-z]{2,12})\/([A-Za-z]{2,12})\b")
MULTISPACE_RE = re.compile(r"\s+")
BRACKET_STYLE_RE = re.compile(r"\[[^\]]+\]\s*")
PUNCT_SENTENCE_RE = re.compile(r"(?<=[.!?;:])\s+")

# Number normalization patterns
_PCT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*%")
_SCI_RE = re.compile(r"(\d+(?:\.\d+)?)[eE]([+-]?\d+)")
_KILO_RE = re.compile(r"(\d+(?:\.\d+)?)k\b", re.I)
_MILLION_RE = re.compile(r"(\d+(?:\.\d+)?)M\b")
_BILLION_RE = re.compile(r"(\d+(?:\.\d+)?)B\b")
CLAUSE_SPLIT_RE = re.compile(r"(?<=[,])\s+")

GREEK_MAP = {
    "α": "alpha",
    "β": "beta",
    "γ": "gamma",
    "δ": "delta",
    "ε": "epsilon",
    "θ": "theta",
    "λ": "lambda",
    "μ": "mu",
    "π": "pi",
    "σ": "sigma",
    "τ": "tau",
    "φ": "phi",
    "ω": "omega",
}

AUTO_SPELLED_ACRONYM_MAX_LEN = 3
TECHNICAL_BACKEND_THRESHOLD = 0.18
HEAVY_TECHNICAL_THRESHOLD = 0.24


def patch_hf_hub_download_compat() -> None:
    """Allow older speechbrain callers to work with newer huggingface_hub."""
    if getattr(huggingface_hub.hf_hub_download, "_paper2video_compat", False):
        return

    signature = inspect.signature(huggingface_hub.hf_hub_download)
    original_download = huggingface_hub.hf_hub_download

    def compat_hf_hub_download(*args, **kwargs):
        filename = kwargs.get("filename")
        if filename is None and len(args) >= 2:
            filename = args[1]
        if "use_auth_token" in kwargs and "token" not in kwargs and "use_auth_token" not in signature.parameters:
            kwargs["token"] = kwargs.pop("use_auth_token")
        else:
            if "use_auth_token" not in signature.parameters:
                kwargs.pop("use_auth_token", None)
        try:
            return original_download(*args, **kwargs)
        except huggingface_hub.errors.RemoteEntryNotFoundError as exc:
            raise HTTPError(f"404 Client Error: {exc}") from exc
        except Exception as exc:
            # speechbrain probes for an optional `custom.py`; in offline mode,
            # treat lookup failures the same as "file not found" so loading can continue.
            if filename == "custom.py":
                message = str(exc).lower()
                offline_markers = (
                    "network is unreachable",
                    "client has been closed",
                    "connection",
                    "temporary failure in name resolution",
                )
                if any(marker in message for marker in offline_markers):
                    raise HTTPError("404 Client Error: optional custom.py unavailable offline") from exc
            raise

    compat_hf_hub_download._paper2video_compat = True
    huggingface_hub.hf_hub_download = compat_hf_hub_download


def configure_hf_cache_home() -> None:
    if any(os.environ.get(key) for key in ("HF_HOME", "HUGGINGFACE_HUB_CACHE", "HF_HUB_CACHE")):
        return
    if os.path.isdir(DEFAULT_HF_CACHE_HOME):
        os.environ["HF_HOME"] = DEFAULT_HF_CACHE_HOME


def resolve_hf_hub_cache_dir() -> Optional[str]:
    for env_key in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
        cache_dir = os.environ.get(env_key)
        if cache_dir:
            return cache_dir

    hf_home = os.environ.get("HF_HOME")
    if not hf_home:
        return None
    if os.path.basename(os.path.normpath(hf_home)) == "hub":
        return hf_home
    return os.path.join(hf_home, "hub")


@dataclass
class ChunkPlan:
    chunk_index: int
    original_text: str
    normalized_text: str
    rendered_text: str
    role: str
    backend: str
    speed: float
    pause_ms: int
    technical_density: float
    emphasis_terms: List[str]
    applied_replacements: List[Dict[str, str]]


def _timing_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def transcribe_with_whisperx(
    audio_path: str,
    lang: str = "en",
    device: Optional[str] = None,
    local_files_only: bool = False,
    model_name: str = DEFAULT_WHISPERX_MODEL,
) -> Tuple[str, List[Dict]]:
    device = device or _timing_device()
    configure_hf_cache_home()
    hf_cache_dir = resolve_hf_hub_cache_dir()
    audio_duration = sf.info(audio_path).duration
    compute_type = "float16" if device == "cuda" else "int8"
    model = whisperx.load_model(
        model_name,
        device=device,
        compute_type=compute_type,
        language=lang,
        vad_options={"vad_onset": 0.05, "vad_offset": 0.01},
        download_root=hf_cache_dir,
        local_files_only=local_files_only,
    )
    result = model.transcribe(audio_path, language=lang)
    segment_text = canonicalize_whitespace(
        " ".join(str(seg.get("text") or "").strip() for seg in result.get("segments", []))
    )

    try:
        model_a, metadata = whisperx.load_align_model(
            language_code=result["language"],
            device=device,
            model_dir=hf_cache_dir,
        )
        result_aligned = whisperx.align(result["segments"], model_a, metadata, audio_path, device)
    except Exception as exc:
        print(f"[WhisperX] Alignment unavailable, falling back to segment text only: {exc}")
        print(f"[WhisperX] Transcribed ref audio ({audio_duration:.2f}s): {repr(segment_text)}")
        return segment_text, []

    words: List[Tuple[str, float]] = []
    word_timestamps: List[Dict] = []
    for seg in result_aligned["segments"]:
        for word in seg.get("words", []):
            token = word["word"].strip()
            score = word.get("score", 1.0)
            words.append((token, score))
            if word.get("start") is not None and word.get("end") is not None:
                word_timestamps.append({
                    "word": token,
                    "start": float(word["start"]),
                    "end": float(word["end"]),
                    "score": score,
                })
    while words and words[-1][1] is not None and words[-1][1] < 0.1:
        words.pop()
        if word_timestamps:
            word_timestamps.pop()
    text = " ".join(token for token, _ in words).strip() or segment_text
    print(f"[WhisperX] Transcribed ref audio ({audio_duration:.2f}s): {repr(text)}")
    return text, word_timestamps


def load_script(script_path: str) -> Dict:
    with open(script_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict) or "sections" not in data:
        raise ValueError(f"Unsupported script format in {script_path}: missing top-level 'sections'")
    return data


def analyze_ref_audio(word_timestamps: List[Dict]) -> Dict:
    """Derive speed_scale and pause_scale from reference audio word-level timestamps."""
    STANDARD_RATE_WPS = 2.8   # typical academic lecture: ~168 wpm
    STANDARD_PAUSE_MS = 180   # baseline pause (matches overview profile)

    if len(word_timestamps) < 4:
        return {"speaking_rate_wps": STANDARD_RATE_WPS, "base_pause_ms": STANDARD_PAUSE_MS,
                "speed_scale": 1.0, "pause_scale": 1.0}

    # Pure speech duration (sum of word spans, excluding inter-word gaps)
    speech_duration = sum(w["end"] - w["start"] for w in word_timestamps)
    speaking_rate_wps = len(word_timestamps) / max(speech_duration, 0.1)

    # Inter-word gaps; keep only gaps > 20 ms (ignore within-word micro-gaps)
    gaps_ms = [
        (word_timestamps[i + 1]["start"] - word_timestamps[i]["end"]) * 1000
        for i in range(len(word_timestamps) - 1)
    ]
    sentence_pauses = [g for g in gaps_ms if g > 150]  # sentence-boundary pauses

    if sentence_pauses:
        base_pause_ms = float(np.median(sentence_pauses))
    else:
        base_pause_ms = STANDARD_PAUSE_MS

    speed_scale = max(0.85, min(1.15, speaking_rate_wps / STANDARD_RATE_WPS))
    pause_scale = max(0.4, min(2.0, base_pause_ms / STANDARD_PAUSE_MS))

    print(
        f"[RefAudio] rate={speaking_rate_wps:.2f} wps  base_pause={base_pause_ms:.0f} ms  "
        f"speed_scale={speed_scale:.3f}  pause_scale={pause_scale:.3f}"
    )
    return {
        "speaking_rate_wps": round(speaking_rate_wps, 3),
        "base_pause_ms": int(round(base_pause_ms)),
        "speed_scale": round(speed_scale, 3),
        "pause_scale": round(pause_scale, 3),
    }


def calibrate_role_profiles(ref_stats: Dict) -> Dict:
    """Scale ROLE_PROFILES to match the reference speaker's natural rate and pause habits."""
    speed_scale = ref_stats.get("speed_scale", 1.0)
    pause_scale = ref_stats.get("pause_scale", 1.0)
    calibrated = {}
    for role, profile in ROLE_PROFILES.items():
        calibrated[role] = {
            "pause_ms": max(80, round(profile["pause_ms"] * pause_scale)),
            "speed": round(max(0.88, min(1.12, profile["speed"] * speed_scale)), 3),
            "s2_style": profile["s2_style"],
        }
    return calibrated


def load_lexicon(lexicon_path: Optional[str]) -> Dict[str, str]:
    lexicon: Dict[str, str] = {}
    lexicon.update(DEFAULT_AUTO_LEXICON)
    if lexicon_path and os.path.exists(lexicon_path):
        with open(lexicon_path, "r", encoding="utf-8") as f:
            user_lexicon = json.load(f)
        if not isinstance(user_lexicon, dict):
            raise ValueError(f"Lexicon file must be a JSON object: {lexicon_path}")
        lexicon.update({str(k): str(v) for k, v in user_lexicon.items()})
    return lexicon


def canonicalize_whitespace(text: str) -> str:
    return MULTISPACE_RE.sub(" ", text.replace("\n", " ")).strip()


def split_sentences(text: str, max_chars: int = 190) -> List[str]:
    text = canonicalize_whitespace(text)
    if not text:
        return []
    rough = PUNCT_SENTENCE_RE.split(text)
    sentences: List[str] = []
    for item in rough:
        item = item.strip()
        if not item:
            continue
        if len(item) <= max_chars:
            sentences.append(item)
            continue
        clauses = CLAUSE_SPLIT_RE.split(item)
        buffer = ""
        for clause in clauses:
            clause = clause.strip()
            if not clause:
                continue
            candidate = clause if not buffer else f"{buffer} {clause}"
            if len(candidate) <= max_chars:
                buffer = candidate
            else:
                if buffer:
                    sentences.append(buffer)
                buffer = clause
        if buffer:
            sentences.append(buffer)
    return sentences or [text]


def build_fallback_ref_text(
    sections: Sequence[Dict],
    ref_text: str = "",
    max_chars: int = DEFAULT_SPEED_PROBE_MAX_CHARS,
) -> str:
    candidates = split_sentences(ref_text or "", max_chars=max_chars)
    for section in sections[:3]:
        narration = str(section.get("narration") or "").strip()
        candidates.extend(split_sentences(narration, max_chars=max_chars))

    for text in candidates:
        normalized = canonicalize_whitespace(text)
        if len(normalized) >= 12:
            return normalized
    return DEFAULT_FALLBACK_REF_TEXT


def build_speed_probe_text(ref_text: str, sections: Sequence[Dict], max_chars: int = DEFAULT_SPEED_PROBE_MAX_CHARS) -> str:
    candidates = split_sentences(ref_text or "", max_chars=max_chars)
    for section in sections[:3]:
        narration = str(section.get("narration") or "").strip()
        candidates.extend(split_sentences(narration, max_chars=max_chars))

    for text in candidates:
        normalized = canonicalize_whitespace(text)
        if len(normalized) >= 24:
            return normalized[:max_chars].strip()
    return canonicalize_whitespace(ref_text or "")[:max_chars].strip()


def get_slide_segment(slide_index: int, total_slides: int) -> str:
    if total_slides <= 1:
        return "front"
    ratio = (slide_index + 0.5) / max(total_slides, 1)
    if ratio < (1.0 / 3.0):
        return "front"
    if ratio < (2.0 / 3.0):
        return "middle"
    return "back"


def build_segment_probe_texts(
    ref_text: str,
    sections: Sequence[Dict],
    max_chars: int = DEFAULT_SPEED_PROBE_MAX_CHARS,
) -> Dict[str, str]:
    total_slides = len(sections)
    grouped: Dict[str, List[Dict]] = {name: [] for name in SEGMENT_NAMES}
    for slide_index, section in enumerate(sections):
        grouped[get_slide_segment(slide_index, total_slides)].append(section)

    probe_texts: Dict[str, str] = {}
    for segment in SEGMENT_NAMES:
        segment_sections = grouped.get(segment) or []
        candidates: List[str] = []
        for section in segment_sections:
            narration = str(section.get("narration") or "").strip()
            candidates.extend(split_sentences(narration, max_chars=max_chars))
        for text in candidates:
            normalized = canonicalize_whitespace(text)
            if len(normalized) >= 24:
                probe_texts[segment] = normalized[:max_chars].strip()
                break
        else:
            probe_texts[segment] = build_speed_probe_text(ref_text, segment_sections or sections, max_chars=max_chars)
    return probe_texts


def infer_role(title: str, text: str, slide_index: int, total_slides: int, chapter: str = "") -> str:
    # Chapter title is a stronger signal than narration keywords — check it first
    if chapter:
        for pattern, role in _CHAPTER_ROLE_PATTERNS:
            if pattern.search(chapter):
                return role

    blob = f"{title} {text}".lower()
    scores = {}
    for role, keywords in ROLE_KEYWORDS.items():
        scores[role] = sum(1 for word in keywords if word in blob)

    if slide_index == 0:
        scores["overview"] += 2
    if slide_index == total_slides - 1:
        scores["conclusion"] += 2

    # Early slides (positions 1..20%) are likely motivation/background
    if 0 < slide_index <= max(1, int(total_slides * 0.2)):
        scores["overview"] += 1

    # Motivation/problem-statement language pushes toward overview
    scores["overview"] += sum(1 for w in MOTIVATION_KEYWORDS if w in blob)

    # Result verbs + comparison words strongly indicate a result slide
    if _RESULT_VERB_RE.search(blob) and _RESULT_CMP_RE.search(blob):
        scores["result"] += 3

    if re.search(r"\b(loss|objective|equation|theorem|proof|x_|y_|z_)\b", blob):
        scores["formula"] += 2

    role = max(scores, key=scores.get)
    if scores[role] == 0:
        return "method"
    return role


def compute_technical_density(text: str) -> float:
    if not text:
        return 0.0
    tokens = re.findall(r"[A-Za-z0-9_\-/]+", text)
    if not tokens:
        return 0.0
    technical = 0
    for token in tokens:
        if any(ch.isdigit() for ch in token) or "_" in token or "/" in token:
            technical += 1
            continue
        if token.isupper() and len(token) >= 2:
            technical += 1
            continue
        if "-" in token and not token.islower():
            technical += 1
    return round(technical / max(len(tokens), 1), 4)


def auto_expand_acronym(token: str) -> Optional[str]:
    if not token.isalpha() or len(token) > AUTO_SPELLED_ACRONYM_MAX_LEN:
        return None
    return " ".join(token)


def extract_emphasis_terms(text: str, limit: int = 5) -> List[str]:
    terms = []
    seen = set()
    for match in UPPERCASE_TERM_RE.finditer(text):
        token = match.group(0)
        if token not in seen:
            seen.add(token)
            terms.append(token)
        if len(terms) >= limit:
            break
    return terms


def replace_preserving_case(text: str, src: str, dst: str) -> Tuple[str, bool]:
    escaped = re.escape(src)
    pattern = re.compile(rf"(?<!\w){escaped}(?!\w)", re.IGNORECASE)

    def repl(match: re.Match) -> str:
        value = match.group(0)
        if value.isupper():
            return dst.upper()
        if value[:1].isupper():
            return dst[:1].upper() + dst[1:]
        return dst

    new_text, count = pattern.subn(repl, text)
    return new_text, count > 0


def apply_lexicon(text: str, lexicon: Dict[str, str], enable_auto: bool = True) -> Tuple[str, List[Dict[str, str]]]:
    working = text
    replacements: List[Dict[str, str]] = []

    if enable_auto:
        for symbol, spoken in GREEK_MAP.items():
            if symbol in working:
                working = working.replace(symbol, spoken)
                replacements.append({"source": symbol, "target": spoken, "kind": "greek"})

        def subscript_repl(match: re.Match) -> str:
            source = match.group(0)
            target = f"{match.group(1)} sub {match.group(2)}"
            replacements.append({"source": source, "target": target, "kind": "subscript"})
            return target

        working = SUBSCRIPT_RE.sub(subscript_repl, working)

        def slash_repl(match: re.Match) -> str:
            source = match.group(0)
            target = f"{match.group(1)} slash {match.group(2)}"
            replacements.append({"source": source, "target": target, "kind": "slash"})
            return target

        working = SLASH_TERM_RE.sub(slash_repl, working)

        # Number / unit normalization
        def _norm_num(m: re.Match, fmt: str) -> str:
            result = fmt.format(m.group(1))
            replacements.append({"source": m.group(0), "target": result, "kind": "number"})
            return result

        def _sci_repl(m: re.Match) -> str:
            exp = int(m.group(2))
            spoken = f"{m.group(1)} times 10 to the {'negative ' if exp < 0 else ''}{abs(exp)}"
            replacements.append({"source": m.group(0), "target": spoken, "kind": "number"})
            return spoken

        working = _PCT_RE.sub(lambda m: _norm_num(m, "{0} percent"), working)
        working = _SCI_RE.sub(_sci_repl, working)
        working = _KILO_RE.sub(lambda m: _norm_num(m, "{0} thousand"), working)
        working = _MILLION_RE.sub(lambda m: _norm_num(m, "{0} million"), working)
        working = _BILLION_RE.sub(lambda m: _norm_num(m, "{0} billion"), working)

        auto_terms = set(extract_emphasis_terms(working, limit=20))
        for token in sorted(auto_terms, key=len, reverse=True):
            if token in lexicon:
                continue
            target = auto_expand_acronym(token)
            if not target:
                continue
            new_working, changed = replace_preserving_case(working, token, target)
            if changed:
                working = new_working
                replacements.append({"source": token, "target": target, "kind": "acronym"})

    for source, target in sorted(lexicon.items(), key=lambda x: len(x[0]), reverse=True):
        new_working, changed = replace_preserving_case(working, source, target)
        if changed:
            working = new_working
            replacements.append({"source": source, "target": target, "kind": "lexicon"})

    working = canonicalize_whitespace(working)
    return working, replacements


def render_for_backend(normalized_text: str, role: str, backend: str) -> str:
    text = normalized_text.strip()
    if backend == "s2pro":
        style = ROLE_PROFILES[role]["s2_style"]
        return f"{style} {text}".strip()
    return BRACKET_STYLE_RE.sub("", text).strip()


def choose_backend(
    requested_backend: str,
    role: str,
    technical_density: float,
    s2pro_available: bool,
    fallback_backend: str,
    prioritize_similarity: bool = False,
) -> str:
    if prioritize_similarity and requested_backend == "auto":
        return fallback_backend

    if requested_backend == "auto":
        preferred = "s2pro" if role in {"overview", "result", "conclusion"} else "f5"
        if technical_density >= TECHNICAL_BACKEND_THRESHOLD:
            preferred = "f5"
        if preferred == "s2pro" and not s2pro_available:
            return fallback_backend
        return preferred

    if requested_backend == "s2pro" and not s2pro_available:
        return fallback_backend
    return requested_backend


def smooth_speed(current_speed: float, previous_speed: Optional[float], text_len: Optional[int] = None) -> float:
    if previous_speed is None:
        base = current_speed
    else:
        base = previous_speed * 0.6 + current_speed * 0.4
    # Keep sentence-length pacing conservative: only a small nudge for very short/long chunks.
    if text_len is not None:
        nudge = max(-0.005, min(0.005, (140 - text_len) * 0.00005))
        base += nudge
    return round(base, 3)


def resample_audio_if_needed(audio: np.ndarray, src_sr: int, target_sr: int) -> np.ndarray:
    if src_sr == target_sr:
        return audio
    if audio.ndim == 1:
        audio = audio[:, None]
    old_len = audio.shape[0]
    new_len = max(1, int(round(old_len * target_sr / src_sr)))
    old_positions = np.linspace(0.0, 1.0, old_len, endpoint=False)
    new_positions = np.linspace(0.0, 1.0, new_len, endpoint=False)
    channels = []
    for channel in range(audio.shape[1]):
        channels.append(np.interp(new_positions, old_positions, audio[:, channel]))
    stacked = np.stack(channels, axis=1)
    if stacked.shape[1] == 1:
        return stacked[:, 0].astype(np.float32)
    return stacked.astype(np.float32)


class SpeakerSimilarityScorer:
    def __init__(self, model_name: str, device: Optional[str] = None) -> None:
        configure_hf_cache_home()
        patch_hf_hub_download_compat()
        try:
            from pyannote.audio import Audio
            from pyannote.audio.pipelines.speaker_verification import PretrainedSpeakerEmbedding
            from scipy.spatial.distance import cosine
        except ImportError as exc:
            raise RuntimeError(
                "Similarity-based speed guard requires pyannote.audio and scipy."
            ) from exc

        self._audio_cls = Audio
        self._embedding_cls = PretrainedSpeakerEmbedding
        self._cosine = cosine
        self._model_name = model_name
        self._device = device or _timing_device()
        self._embedding_model = None
        self._audio_loader = None

    def _get_audio_loader(self):
        if self._audio_loader is None:
            self._audio_loader = self._audio_cls(sample_rate=16000)
        return self._audio_loader

    def _get_embedding_model(self):
        if self._embedding_model is None:
            self._embedding_model = self._embedding_cls(self._model_name, device=self._device)
        return self._embedding_model

    def _load_waveform(self, audio_path: str):
        waveform, _ = self._get_audio_loader()(audio_path)
        if waveform.ndim != 2 or waveform.shape[0] == 0:
            raise RuntimeError(f"Unexpected waveform shape for {audio_path}: {tuple(waveform.shape)}")
        return waveform[0:1].unsqueeze(0)

    @staticmethod
    def _flatten_embedding(embedding) -> np.ndarray:
        if hasattr(embedding, "detach"):
            embedding = embedding.detach().cpu().numpy()
        return np.asarray(embedding).reshape(-1)

    def compute_similarity(self, audio_path_1: str, audio_path_2: str) -> float:
        embedding_model = self._get_embedding_model()
        embedding1 = self._flatten_embedding(embedding_model(self._load_waveform(audio_path_1)))
        embedding2 = self._flatten_embedding(embedding_model(self._load_waveform(audio_path_2)))
        return float(1 - self._cosine(embedding1, embedding2))


def build_speed_probe_candidates(center_speed: float) -> List[float]:
    del center_speed
    candidates = {
        round(max(0.90, min(1.10, 1.0 + delta)), 3)
        for delta in DEFAULT_SPEED_PROBE_DELTAS
    }
    return sorted(candidates)


def calibrate_backend_speed_guard(
    backend_name: str,
    backends: Dict[str, object],
    args: argparse.Namespace,
    scorer: SpeakerSimilarityScorer,
    probe_text: str,
    ref_audio: str,
    ref_text: str,
    center_speed: float,
    tolerance: float,
) -> Dict:
    if not probe_text:
        return {"enabled": False, "reason": "empty_probe_text"}

    backend = get_backend(backend_name, backends, args)
    candidate_speeds = build_speed_probe_candidates(center_speed)
    scores = []
    failures = []

    for speed in candidate_speeds:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            backend.synthesize(probe_text, tmp_path, ref_audio, ref_text, speed)
            similarity = scorer.compute_similarity(tmp_path, ref_audio)
            scores.append({"speed": speed, "similarity": round(similarity, 6)})
        except Exception as exc:
            print(f"[SpeedGuard] backend={backend_name} speed={speed:.3f} failed: {exc}")
            failures.append({
                "speed": speed,
                "error_type": type(exc).__name__,
                "error": str(exc),
            })
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    if not scores:
        return {
            "enabled": False,
            "reason": "probe_failed",
            "probe_failures": failures,
        }

    best = max(scores, key=lambda item: item["similarity"])
    ranked_scores = sorted(scores, key=lambda item: item["similarity"], reverse=True)
    second_best_similarity = ranked_scores[1]["similarity"] if len(ranked_scores) > 1 else None
    allowed = [item for item in scores if item["similarity"] >= best["similarity"] - tolerance]
    min_speed = min(item["speed"] for item in allowed)
    max_speed = max(item["speed"] for item in allowed)

    print(
        f"[SpeedGuard] backend={backend_name} best_speed={best['speed']:.3f} "
        f"best_sim={best['similarity']:.4f} keep_range=[{min_speed:.3f}, {max_speed:.3f}]"
    )
    return {
        "enabled": True,
        "probe_text": probe_text,
        "center_speed": round(center_speed, 3),
        "best_speed": best["speed"],
        "best_similarity": best["similarity"],
        "second_best_similarity": second_best_similarity,
        "min_speed": min_speed,
        "max_speed": max_speed,
        "tolerance": tolerance,
        "candidate_scores": scores,
        "probe_failures": failures,
    }


def smooth_segment_best_speeds(raw_speeds: Dict[str, float], fallback_speed: float) -> Dict[str, float]:
    front = raw_speeds.get("front", fallback_speed)
    middle = raw_speeds.get("middle", fallback_speed)
    back = raw_speeds.get("back", fallback_speed)
    return {
        "front": round(0.8 * front + 0.2 * middle, 3),
        "middle": round(0.2 * front + 0.6 * middle + 0.2 * back, 3),
        "back": round(0.2 * middle + 0.8 * back, 3),
    }


def build_segment_speed_guards(
    backend_name: str,
    backends: Dict[str, object],
    args: argparse.Namespace,
    scorer: SpeakerSimilarityScorer,
    probe_texts: Dict[str, str],
    ref_audio: str,
    ref_text: str,
    center_speed: float,
) -> Dict[str, Dict]:
    guards: Dict[str, Dict] = {}
    raw_speeds: Dict[str, float] = {}
    for segment in SEGMENT_NAMES:
        guard = calibrate_backend_speed_guard(
            backend_name=backend_name,
            backends=backends,
            args=args,
            scorer=scorer,
            probe_text=probe_texts.get(segment, ""),
            ref_audio=ref_audio,
            ref_text=ref_text,
            center_speed=center_speed,
            tolerance=args.speed_similarity_tolerance,
        )
        guard["segment"] = segment
        guards[segment] = guard
        if guard.get("enabled") and guard.get("best_speed") is not None:
            raw_speeds[segment] = float(guard["best_speed"])
        else:
            raw_speeds[segment] = center_speed

    smoothed = smooth_segment_best_speeds(raw_speeds, fallback_speed=center_speed)
    for segment in SEGMENT_NAMES:
        guards[segment]["smoothed_speed"] = smoothed[segment]
        guards[segment]["raw_best_speed"] = raw_speeds[segment]
    return guards


def apply_speed_guard_to_slide_plan(
    slide_plan: Dict,
    backends: Dict[str, object],
    args: argparse.Namespace,
    ref_audio: str,
    ref_text: str,
    probe_text: str,
    ref_stats: Dict,
    guard_cache: Dict[str, Dict],
    scorer: Optional[SpeakerSimilarityScorer],
    total_slides: int,
    segment_guard_profiles: Optional[Dict[str, Dict[str, Dict]]] = None,
) -> None:
    if scorer is None:
        return

    center_speed = round(max(0.94, min(1.06, ref_stats.get("speed_scale", 1.0))), 3)
    slide_segment = get_slide_segment(slide_plan["slide_index"], total_slides)
    slide_plan["slide_segment"] = slide_segment
    slide_segment_speed: Optional[float] = None
    for chunk in slide_plan["chunks"]:
        backend_name = chunk["backend"]
        if args.prioritize_similarity and segment_guard_profiles:
            guard = (segment_guard_profiles.get(backend_name) or {}).get(slide_segment)
        else:
            guard = guard_cache.get(backend_name)
            if guard is None:
                guard = calibrate_backend_speed_guard(
                    backend_name=backend_name,
                    backends=backends,
                    args=args,
                    scorer=scorer,
                    probe_text=probe_text,
                    ref_audio=ref_audio,
                    ref_text=ref_text,
                    center_speed=center_speed,
                    tolerance=args.speed_similarity_tolerance,
                )
                guard_cache[backend_name] = guard

        chunk["speed_before_guard"] = chunk["speed"]
        if guard.get("enabled"):
            chunk["speed"] = round(min(max(chunk["speed"], guard["min_speed"]), guard["max_speed"]), 3)
            chunk["speed_guard"] = {
                "backend": backend_name,
                "segment": slide_segment,
                "min_speed": guard["min_speed"],
                "max_speed": guard["max_speed"],
                "best_speed": guard["best_speed"],
                "raw_best_speed": guard.get("raw_best_speed", guard["best_speed"]),
                "smoothed_speed": guard.get("smoothed_speed"),
                "best_similarity": guard.get("best_similarity"),
                "second_best_similarity": guard.get("second_best_similarity"),
            }
            if args.prioritize_similarity and guard.get("smoothed_speed") is not None:
                slide_segment_speed = float(guard["smoothed_speed"])
        else:
            chunk["speed_guard"] = {"backend": backend_name, "disabled_reason": guard.get("reason", "unknown")}

    slide_plan["avg_speed"] = round(
        sum(chunk["speed"] for chunk in slide_plan["chunks"]) / max(len(slide_plan["chunks"]), 1),
        3,
    )
    if slide_segment_speed is not None:
        slide_plan["segment_speed"] = round(slide_segment_speed, 3)


class F5Backend:
    name = "f5"
    _shared_model = None

    def __init__(self, seed: Optional[int] = None) -> None:
        self._seed = seed

    @classmethod
    def _get_model(cls):
        if cls._shared_model is None:
            cls._shared_model = F5TTS()
        return cls._shared_model

    def synthesize(self, text: str, save_path: str, ref_audio: str, ref_text: str, speed: Optional[float]) -> None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, "wb") as f:
            pass
        infer_kwargs = dict(
            ref_file=ref_audio,
            ref_text=ref_text,
            gen_text=text,
            file_wave=save_path,
            seed=self._seed,
        )
        if speed is not None:
            infer_kwargs["speed"] = speed
        self._get_model().infer(**infer_kwargs)


class S2ProBackend:
    name = "s2pro"

    def __init__(self, api_key: Optional[str], model: str = "s2-pro", latency: str = "normal") -> None:
        try:
            from fishaudio import FishAudio
            from fishaudio.types import ReferenceAudio
        except ImportError as exc:
            raise RuntimeError(
                "S2-Pro requires fish-audio-sdk. Install it with `pip install fish-audio-sdk`."
            ) from exc
        self._client = FishAudio(api_key=api_key) if api_key else FishAudio()
        self._reference_audio_cls = ReferenceAudio
        self._model = model
        self._latency = latency

    def synthesize(self, text: str, save_path: str, ref_audio: str, ref_text: str, speed: Optional[float]) -> None:
        with open(ref_audio, "rb") as f:
            references = [self._reference_audio_cls(audio=f.read(), text=ref_text)]
        audio_bytes = self._client.tts.convert(
            text=text,
            references=references,
            format="wav",
            latency=self._latency,
            speed=float(speed if speed is not None else 1.0),
            model=self._model,
        )
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, "wb") as f:
            f.write(audio_bytes)


def detect_s2pro_availability(args: argparse.Namespace) -> bool:
    if not args.enable_s2pro:
        return False
    api_key = args.fish_api_key or os.environ.get("FISH_API_KEY")
    if not api_key:
        print("[S2-Pro] Disabled: missing Fish Audio API key")
        return False
    try:
        import fishaudio  # noqa: F401
    except ImportError:
        print("[S2-Pro] Disabled: fish-audio-sdk is not installed")
        return False
    return True


def get_backend(backend_name: str, backends: Dict[str, object], args: argparse.Namespace):
    if backend_name in backends:
        return backends[backend_name]
    if backend_name == "f5":
        backends[backend_name] = F5Backend(seed=getattr(args, "seed", None))
        return backends[backend_name]
    if backend_name == "s2pro":
        backends[backend_name] = S2ProBackend(
            api_key=args.fish_api_key or os.environ.get("FISH_API_KEY"),
            model=args.s2pro_model,
            latency=args.s2pro_latency,
        )
        return backends[backend_name]
    raise ValueError(f"Unsupported backend: {backend_name}")


def synthesize_chunk_audio(
    backend_name: str,
    backends: Dict[str, object],
    args: argparse.Namespace,
    rendered_text: str,
    ref_audio: str,
    ref_text: str,
    speed: Optional[float],
    fresh_instance: bool = False,
) -> Tuple[np.ndarray, int]:
    if fresh_instance:
        if backend_name == "f5":
            backend = F5Backend(seed=getattr(args, "seed", None))
        elif backend_name == "s2pro":
            backend = S2ProBackend(
                api_key=args.fish_api_key or os.environ.get("FISH_API_KEY"),
                model=args.s2pro_model,
                latency=args.s2pro_latency,
            )
        else:
            raise ValueError(f"Unsupported backend: {backend_name}")
    else:
        backend = get_backend(backend_name, backends, args)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = tmp.name
    try:
        backend.synthesize(rendered_text, tmp_path, ref_audio, ref_text, speed)
        audio, sr = sf.read(tmp_path, dtype="float32")
        return audio, sr
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def concat_audio_segments(segments: Sequence[Tuple[np.ndarray, int]], pauses_ms: Sequence[int]) -> Tuple[np.ndarray, int]:
    if not segments:
        raise ValueError("No audio segments to concatenate")
    target_sr = segments[0][1]
    merged: List[np.ndarray] = []
    for idx, (audio, sr) in enumerate(segments):
        if sr != target_sr:
            audio = resample_audio_if_needed(audio, sr, target_sr)
        merged.append(audio.astype(np.float32))
        pause_ms = pauses_ms[idx] if idx < len(pauses_ms) else 0
        if pause_ms > 0 and idx < len(segments) - 1:
            silence_len = max(1, int(round(target_sr * pause_ms / 1000.0)))
            if audio.ndim == 1:
                merged.append(np.zeros(silence_len, dtype=np.float32))
            else:
                merged.append(np.zeros((silence_len, audio.shape[1]), dtype=np.float32))
    combined = np.concatenate(merged, axis=0)
    return combined, target_sr


def save_json(path: str, payload: Dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def build_chunk_plan(
    text: str,
    role: str,
    requested_backend: str,
    fallback_backend: str,
    s2pro_available: bool,
    lexicon: Dict[str, str],
    enable_auto_lexicon: bool,
    previous_speed: Optional[float],
    visual_pause_bonus: int = 0,
    visual_speed_penalty: float = 0.0,
    role_profiles: Optional[Dict] = None,
    prioritize_similarity: bool = False,
    similarity_center_speed: Optional[float] = None,
) -> ChunkPlan:
    profiles = role_profiles if role_profiles is not None else ROLE_PROFILES
    technical_density = compute_technical_density(text)
    backend = choose_backend(
        requested_backend,
        role,
        technical_density,
        s2pro_available,
        fallback_backend,
        prioritize_similarity=prioritize_similarity,
    )
    normalized_text, replacements = apply_lexicon(text, lexicon, enable_auto=enable_auto_lexicon)
    if prioritize_similarity:
        center_speed = similarity_center_speed if similarity_center_speed is not None else 1.0
        smoothed_speed = smooth_speed(center_speed, previous_speed, text_len=len(text))
        target_speed = round(max(0.97, min(1.03, smoothed_speed)), 3)
    else:
        target_speed = smooth_speed(profiles[role]["speed"], previous_speed, text_len=len(text))
        target_speed = round(max(0.93, target_speed - visual_speed_penalty), 3)
    pause_ms = profiles[role]["pause_ms"] + visual_pause_bonus
    if not prioritize_similarity and technical_density >= HEAVY_TECHNICAL_THRESHOLD:
        pause_ms += 20
        target_speed = min(target_speed, 0.98)
    if not prioritize_similarity and len(normalized_text) >= 220:
        pause_ms += 10
    rendered_text = render_for_backend(normalized_text, role, backend)
    return ChunkPlan(
        chunk_index=-1,
        original_text=text,
        normalized_text=normalized_text,
        rendered_text=rendered_text,
        role=role,
        backend=backend,
        speed=target_speed,
        pause_ms=pause_ms,
        technical_density=technical_density,
        emphasis_terms=extract_emphasis_terms(text),
        applied_replacements=replacements,
    )


def create_slide_plan(
    slide_index: int,
    total_slides: int,
    section: Dict,
    requested_backend: str,
    fallback_backend: str,
    s2pro_available: bool,
    lexicon: Dict[str, str],
    enable_auto_lexicon: bool,
    previous_summary: Optional[Dict],
    role_profiles: Optional[Dict] = None,
    prioritize_similarity: bool = False,
    similarity_center_speed: Optional[float] = None,
) -> Dict:
    visual_text = section.get("visual_text") or {}
    title = str(
        section.get("title")
        or section.get("heading")
        or section.get("chapter")
        or visual_text.get("caption")
        or f"Slide {slide_index}"
    )
    chapter = str(section.get("chapter") or "")
    narration = str(section.get("narration") or "").strip()
    visual_elements = section.get("visual_elements") or {}
    role = infer_role(title, narration, slide_index, total_slides, chapter=chapter)

    # visual_elements softly adjust pacing; avoid hard role switches unless the text already signals them.
    has_equations = bool(visual_elements.get("equation"))
    has_table = bool(visual_elements.get("table"))
    n_images = len(visual_elements.get("image_path") or [])
    visual_pause_bonus = 0
    visual_speed_penalty = 0.0
    if has_table:
        visual_pause_bonus += 20
    if has_equations and role != "formula":
        visual_pause_bonus += 15
        visual_speed_penalty += 0.005
    if n_images >= 3:
        visual_speed_penalty += 0.005
    if prioritize_similarity:
        visual_pause_bonus = 0
        visual_speed_penalty = 0.0

    sentence_chunks = split_sentences(narration)
    previous_speed = previous_summary["avg_speed"] if previous_summary else None

    chunks: List[ChunkPlan] = []
    for chunk_index, sentence in enumerate(sentence_chunks):
        chunk_plan = build_chunk_plan(
            sentence,
            role=role,
            requested_backend=requested_backend,
            fallback_backend=fallback_backend,
            s2pro_available=s2pro_available,
            lexicon=lexicon,
            enable_auto_lexicon=enable_auto_lexicon,
            previous_speed=previous_speed,
            visual_pause_bonus=visual_pause_bonus,
            visual_speed_penalty=visual_speed_penalty,
            role_profiles=role_profiles,
            prioritize_similarity=prioritize_similarity,
            similarity_center_speed=similarity_center_speed,
        )
        chunk_plan.chunk_index = chunk_index
        chunks.append(chunk_plan)
        previous_speed = chunk_plan.speed

    # Intra-slide speed arc: first chunk slightly slower (topic intro),
    # last chunk slightly faster (wrap-up). Only applied when ≥3 chunks.
    if len(chunks) >= 3 and not prioritize_similarity:
        chunks[0].speed = round(max(0.93, chunks[0].speed - 0.005), 3)
        chunks[-1].speed = round(min(1.02, chunks[-1].speed + 0.005), 3)

    continuity = {
        "previous_role": previous_summary["role"] if previous_summary else None,
        "speed_anchor": previous_summary["avg_speed"] if previous_summary else None,
        "carried_terms": previous_summary["top_terms"] if previous_summary else [],
    }

    avg_speed = round(sum(chunk.speed for chunk in chunks) / max(len(chunks), 1), 3)
    top_terms = []
    for chunk in chunks:
        for term in chunk.emphasis_terms:
            if term not in top_terms:
                top_terms.append(term)
            if len(top_terms) >= 5:
                break
        if len(top_terms) >= 5:
            break

    return {
        "slide_index": slide_index,
        "title": title,
        "role": role,
        "raw_narration": narration,
        "continuity": continuity,
        "avg_speed": avg_speed,
        "top_terms": top_terms,
        "chunks": [
            {
                "chunk_index": chunk.chunk_index,
                "role": chunk.role,
                "backend": chunk.backend,
                "speed": chunk.speed,
                "pause_ms": chunk.pause_ms,
                "technical_density": chunk.technical_density,
                "original_text": chunk.original_text,
                "normalized_text": chunk.normalized_text,
                "rendered_text": chunk.rendered_text,
                "emphasis_terms": chunk.emphasis_terms,
                "applied_replacements": chunk.applied_replacements,
            }
            for chunk in chunks
        ],
    }


def synthesize_slide(
    slide_plan: Dict,
    backends: Dict[str, object],
    args: argparse.Namespace,
    ref_audio: str,
    ref_text: str,
    out_wav_path: str,
    previous_role: Optional[str] = None,
) -> Dict:
    if args.prioritize_similarity and slide_plan["chunks"] and all(
        chunk["backend"] == "f5" for chunk in slide_plan["chunks"]
    ):
        slide_text = canonicalize_whitespace(slide_plan.get("raw_narration") or "")
        if slide_text:
            slide_speed = slide_plan.get("segment_speed")
            speed_source = "segment_smoothed_speed"
            if slide_speed is None:
                slide_speed = slide_plan.get("avg_speed")
                speed_source = "avg_speed"
            if slide_speed is not None:
                slide_speed = round(float(slide_speed), 3)
            audio, sr = synthesize_chunk_audio(
                backend_name="f5",
                backends=backends,
                args=args,
                rendered_text=slide_text,
                ref_audio=ref_audio,
                ref_text=ref_text,
                speed=slide_speed,
                fresh_instance=True,
            )
            role_transition_ms = 0

            os.makedirs(os.path.dirname(out_wav_path), exist_ok=True)
            sf.write(out_wav_path, audio, sr)
            slide_duration = round(float(len(audio) / sr), 4)
            return {
                "output_wav": out_wav_path,
                "sample_rate": sr,
                "duration_seconds": slide_duration,
                "role_transition_ms": role_transition_ms,
                "mode": "slide_level_f5_similarity",
                "slide_level_speed": slide_speed,
                "slide_level_speed_source": speed_source,
                "chunks": [
                    {
                        "chunk_index": chunk["chunk_index"],
                        "backend": chunk["backend"],
                        "speed": chunk["speed"],
                        "pause_ms": chunk["pause_ms"],
                    }
                    for chunk in slide_plan["chunks"]
                ],
            }

    segments: List[Tuple[np.ndarray, int]] = []
    pauses: List[int] = []
    chunk_artifacts = []
    for chunk in slide_plan["chunks"]:
        audio, sr = synthesize_chunk_audio(
            backend_name=chunk["backend"],
            backends=backends,
            args=args,
            rendered_text=chunk["rendered_text"],
            ref_audio=ref_audio,
            ref_text=ref_text,
            speed=chunk["speed"],
        )
        segments.append((audio, sr))
        pauses.append(chunk["pause_ms"])
        duration = round(float(len(audio) / sr), 4)
        chunk_artifacts.append({
            "chunk_index": chunk["chunk_index"],
            "backend": chunk["backend"],
            "speed": chunk["speed"],
            "pause_ms": chunk["pause_ms"],
            "duration_seconds": duration,
        })

    combined, sr = concat_audio_segments(segments, pauses)

    # Role-transition boundary pause: append extra silence when role changes
    role_transition_ms = 0
    if previous_role is not None and previous_role != slide_plan["role"]:
        role_transition_ms = 50
        silence_len = max(1, int(round(sr * role_transition_ms / 1000.0)))
        boundary_silence = np.zeros(silence_len, dtype=np.float32) if combined.ndim == 1 else np.zeros((silence_len, combined.shape[1]), dtype=np.float32)
        combined = np.concatenate([combined, boundary_silence], axis=0)

    os.makedirs(os.path.dirname(out_wav_path), exist_ok=True)
    sf.write(out_wav_path, combined, sr)
    slide_duration = round(float(len(combined) / sr), 4)
    return {
        "output_wav": out_wav_path,
        "sample_rate": sr,
        "duration_seconds": slide_duration,
        "role_transition_ms": role_transition_ms,
        "chunks": chunk_artifacts,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Innovative TTS generator for Paper2Video")
    parser.add_argument("--script_path", type=str, required=True, help="Path to script.json")
    parser.add_argument("--speech_save_dir", type=str, required=True, help="Output directory for {idx}.wav files")
    parser.add_argument("--ref_audio", type=str, required=True, help="Reference audio path")
    parser.add_argument("--ref_text", type=str, default=None, help="Optional transcript for reference audio")
    parser.add_argument("--ref_lang", type=str, default="en", help="Reference audio language for WhisperX")
    parser.add_argument(
        "--allow_asr_downloads",
        action="store_true",
        help="Allow WhisperX to download ASR/alignment models when ref_text is missing. By default only local cache is used.",
    )
    parser.add_argument(
        "--whisperx_model",
        type=str,
        default=DEFAULT_WHISPERX_MODEL,
        help="WhisperX model used when ref_text is missing.",
    )
    parser.add_argument(
        "--backend",
        type=str,
        default="auto",
        choices=["auto", "f5", "s2pro"],
        help="Requested backend. auto routes by slide role and technical density.",
    )
    parser.add_argument(
        "--fallback_backend",
        type=str,
        default="f5",
        choices=["f5"],
        help="Fallback backend when S2-Pro is unavailable.",
    )
    parser.add_argument("--lexicon_path", type=str, default=DEFAULT_LEXICON_PATH, help="Optional pronunciation lexicon JSON")
    parser.add_argument("--disable_auto_lexicon", action="store_true", help="Disable automatic technical text normalization")
    parser.add_argument("--manifest_path", type=str, default=None, help="Output path for the TTS manifest JSON")
    parser.add_argument("--dry_run", action="store_true", help="Only build the plan, do not synthesize audio")
    parser.add_argument("--seed", type=int, default=None, help="Optional RNG seed for F5-TTS chunk synthesis")
    parser.add_argument("--enable_s2pro", action="store_true", help="Enable Fish Audio S2-Pro backend if installed")
    parser.add_argument("--fish_api_key", type=str, default=None, help="Fish Audio API key. Falls back to FISH_API_KEY.")
    parser.add_argument("--s2pro_model", type=str, default="s2-pro", help="Fish Audio model id")
    parser.add_argument(
        "--disable_speed_similarity_guard",
        action="store_true",
        help="Disable speaker-similarity-constrained speed clamping.",
    )
    parser.add_argument(
        "--speaker_embedding_model",
        type=str,
        default=DEFAULT_SPEAKER_EMBEDDING_MODEL,
        help="Speaker embedding model used by the speed similarity guard.",
    )
    parser.add_argument(
        "--speed_similarity_tolerance",
        type=float,
        default=DEFAULT_SPEED_SIMILARITY_TOLERANCE,
        help="Maximum allowed similarity drop from the best probe speed.",
    )
    parser.add_argument(
        "--speed_probe_max_chars",
        type=int,
        default=DEFAULT_SPEED_PROBE_MAX_CHARS,
        help="Maximum probe text length for speed-similarity calibration.",
    )
    parser.add_argument(
        "--s2pro_latency",
        type=str,
        default="normal",
        choices=["normal", "balanced"],
        help="Latency mode for S2-Pro",
    )
    parser.add_argument(
        "--prioritize_similarity",
        action="store_true",
        help="Favor speaker similarity over expressive backend routing and chunk-level speed shaping.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    script = load_script(args.script_path)
    sections = script.get("sections", [])
    if not sections:
        raise ValueError(f"No sections found in {args.script_path}")

    lexicon = load_lexicon(args.lexicon_path)
    backends: Dict[str, object] = {}
    s2pro_available = detect_s2pro_availability(args)

    if args.backend == "s2pro" and not s2pro_available:
        raise RuntimeError(
            "Requested backend 's2pro' but it is unavailable. Install fish-audio-sdk and provide FISH_API_KEY, "
            "or rerun with --backend auto/--backend f5."
        )

    ref_text_source = "provided"
    if args.ref_text:
        ref_text = args.ref_text
        ref_word_timestamps: List[Dict] = []
    else:
        try:
            ref_text, ref_word_timestamps = transcribe_with_whisperx(
                args.ref_audio,
                lang=args.ref_lang,
                local_files_only=not args.allow_asr_downloads,
                model_name=args.whisperx_model,
            )
            if not ref_text.strip():
                raise RuntimeError("empty transcription")
            ref_text_source = "whisperx"
        except Exception as exc:
            ref_text = build_fallback_ref_text(sections)
            ref_word_timestamps = []
            ref_text_source = "script_fallback"
            print(
                "[WhisperX] Reference transcription unavailable; "
                f"using script-derived fallback ref_text instead: {exc}"
            )

    ref_stats = analyze_ref_audio(ref_word_timestamps)
    role_profiles = calibrate_role_profiles(ref_stats)
    probe_text = build_speed_probe_text(ref_text, sections, max_chars=args.speed_probe_max_chars)
    segment_probe_texts = build_segment_probe_texts(ref_text, sections, max_chars=args.speed_probe_max_chars)
    speed_guard_cache: Dict[str, Dict] = {}
    segment_guard_profiles: Dict[str, Dict[str, Dict]] = {}
    similarity_scorer: Optional[SpeakerSimilarityScorer] = None
    speed_guard_requested = not args.disable_speed_similarity_guard and not args.dry_run
    speed_guard_reason: Optional[str] = None
    if speed_guard_requested:
        try:
            similarity_scorer = SpeakerSimilarityScorer(
                model_name=args.speaker_embedding_model,
                device=_timing_device(),
            )
        except Exception as exc:
            speed_guard_reason = str(exc)
            print(f"[SpeedGuard] Disabled: {exc}")
    elif args.dry_run:
        speed_guard_reason = "dry_run"
    else:
        speed_guard_reason = "disabled_by_flag"

    os.makedirs(args.speech_save_dir, exist_ok=True)

    manifest_path = args.manifest_path
    if manifest_path is None:
        result_dir = os.path.dirname(os.path.abspath(args.speech_save_dir.rstrip(os.sep)))
        manifest_path = os.path.join(result_dir, "tts_plan.json")

    manifest = {
        "script_path": os.path.abspath(args.script_path),
        "speech_save_dir": os.path.abspath(args.speech_save_dir),
        "ref_audio": os.path.abspath(args.ref_audio),
        "ref_text": ref_text,
        "ref_text_source": ref_text_source,
        "ref_stats": ref_stats,
        "role_profiles": role_profiles,
        "requested_backend": args.backend,
        "allow_asr_downloads": args.allow_asr_downloads,
        "prioritize_similarity": args.prioritize_similarity,
        "s2pro_available": s2pro_available,
        "speed_similarity_guard": {
            "requested": speed_guard_requested,
            "active": similarity_scorer is not None,
            "reason": speed_guard_reason,
            "probe_text": probe_text,
            "probe_texts": segment_probe_texts,
            "backends": {},
            "segment_backends": {},
        },
        "slides": [],
    }

    if args.prioritize_similarity and similarity_scorer is not None:
        center_speed = round(max(0.94, min(1.06, ref_stats.get("speed_scale", 1.0))), 3)
        segment_guard_profiles["f5"] = build_segment_speed_guards(
            backend_name="f5",
            backends=backends,
            args=args,
            scorer=similarity_scorer,
            probe_texts=segment_probe_texts,
            ref_audio=args.ref_audio,
            ref_text=ref_text,
            center_speed=center_speed,
        )

    previous_summary: Optional[Dict] = None
    for slide_index, section in enumerate(sections):
        slide_plan = create_slide_plan(
            slide_index=slide_index,
            total_slides=len(sections),
            section=section,
            requested_backend=args.backend,
            fallback_backend=args.fallback_backend,
            s2pro_available=s2pro_available,
            lexicon=lexicon,
            enable_auto_lexicon=not args.disable_auto_lexicon,
            previous_summary=previous_summary,
            role_profiles=role_profiles,
            prioritize_similarity=args.prioritize_similarity,
            similarity_center_speed=round(max(0.97, min(1.03, ref_stats.get("speed_scale", 1.0))), 3),
        )
        apply_speed_guard_to_slide_plan(
            slide_plan=slide_plan,
            backends=backends,
            args=args,
            ref_audio=args.ref_audio,
            ref_text=ref_text,
            probe_text=probe_text,
            ref_stats=ref_stats,
            guard_cache=speed_guard_cache,
            scorer=similarity_scorer,
            total_slides=len(sections),
            segment_guard_profiles=segment_guard_profiles,
        )
        wav_path = os.path.join(args.speech_save_dir, f"{slide_index}.wav")
        if args.dry_run:
            synthesis_result = {"output_wav": wav_path, "sample_rate": None, "duration_seconds": None, "chunks": []}
        else:
            print(f"[TTS] Slide {slide_index}: role={slide_plan['role']} chunks={len(slide_plan['chunks'])}")
            synthesis_result = synthesize_slide(
                slide_plan=slide_plan,
                backends=backends,
                args=args,
                ref_audio=args.ref_audio,
                ref_text=ref_text,
                out_wav_path=wav_path,
                previous_role=previous_summary["role"] if previous_summary else None,
            )

        manifest["slides"].append({**slide_plan, "synthesis": synthesis_result})
        previous_summary = {
            "role": slide_plan["role"],
            "avg_speed": slide_plan["avg_speed"],
            "top_terms": slide_plan["top_terms"],
        }

    manifest["speed_similarity_guard"]["backends"] = speed_guard_cache
    manifest["speed_similarity_guard"]["segment_backends"] = segment_guard_profiles
    save_json(manifest_path, manifest)
    print(f"[TTS] Wrote manifest to {manifest_path}")
    if args.dry_run:
        print("[TTS] Dry run only, audio synthesis skipped.")


if __name__ == "__main__":
    main()
