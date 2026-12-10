#!/usr/bin/env python3
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from openai import OpenAI


PAPER_MD_CHAR_LIMIT = 60000


REVISION_SYSTEM_PROMPT = """\
You are revising an existing academic presentation video script for a research paper.

You will receive:
1. The original paper content in Markdown (it may be truncated; treat it as the source of truth for paper facts).
2. The current `script.json`.
3. A user revision request describing what should be added or changed.

Your job is to update the existing script JSON in place rather than rewriting it blindly from scratch.

Hard requirements:
- Return ONLY valid JSON. Do not include any prose, comments, or code fences.
- Return a JSON object with this top-level schema:
  {
    "change_plan": {
      "summary": "",
      "strategy": "local_edit|append_slides|rewrite_suffix",
      "affected_old_slide_indices": [0, 1],
      "affected_new_slide_indices": [0, 1],
      "operations": [
        {
          "action": "modify|add|delete",
          "old_slide_index": 3,
          "new_slide_index": 3,
          "chapter": "",
          "reason": ""
        }
      ]
    },
    "script": {
      "title": "",
      "authors": "",
      "institutions": [],
      "sections": [
        {
          "chapter": "",
          "narration": "",
          "visual_text": {
            "caption": "",
            "bullets": [{"content": ""}]
          },
          "visual_elements": {
            "table": [],
            "table_caption": "",
            "image_caption": "",
            "image_path": [],
            "equation": []
          }
        }
      ]
    }
  }
- Keep every array-valued field as an array.
- Keep the script presentation-ready.
- Make the minimum set of edits required to satisfy the revision request.
- Keep the overall duration roughly similar unless the request clearly requires additional content.
- Only add facts that are supported by the provided paper Markdown or already implied by the current script. Do not invent paper facts.
- When you add new content, place it in the most relevant existing section, or insert a small new section only when necessary.
- `affected_*_slide_indices` must list the smallest possible set of changed slides.
- If adding or deleting a slide shifts downstream slide numbering, set `strategy` to `rewrite_suffix` and mark the affected suffix range.
"""


def _looks_like_html(text: str) -> bool:
    stripped = text.lstrip().lower()
    return stripped.startswith("<!doctype html") or stripped.startswith("<html")


def _content_to_text(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
                continue
            if isinstance(item, dict):
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
                continue
            text = getattr(item, "text", None)
            if isinstance(text, str):
                parts.append(text)
        return "".join(parts)
    return str(content)


def _response_to_text(response) -> str:
    if isinstance(response, str):
        if _looks_like_html(response):
            raise ValueError("Provider returned HTML instead of a chat completion.")
        return response

    output_text = getattr(response, "output_text", None)
    if isinstance(output_text, str) and output_text:
        return output_text

    choices = getattr(response, "choices", None)
    if choices:
        message = getattr(choices[0], "message", None)
        if message is not None:
            text = _content_to_text(getattr(message, "content", None))
            if text:
                return text

    payload = None
    if isinstance(response, dict):
        payload = response
    elif hasattr(response, "model_dump"):
        try:
            payload = response.model_dump()
        except Exception:
            payload = None

    if isinstance(payload, dict):
        output_text = payload.get("output_text")
        if isinstance(output_text, str) and output_text:
            return output_text
        choices = payload.get("choices")
        if isinstance(choices, list) and choices:
            message = choices[0].get("message", {})
            if isinstance(message, dict):
                text = _content_to_text(message.get("content"))
                if text:
                    return text

    raise TypeError(f"Unsupported chat completion response type: {type(response).__name__}")


def _repair_json_escapes(text: str) -> str:
    chars = []
    in_string = False
    escape = False
    i = 0
    n = len(text)

    while i < n:
        ch = text[i]

        if not in_string:
            chars.append(ch)
            if ch == '"':
                in_string = True
            i += 1
            continue

        if escape:
            chars.append(ch)
            escape = False
            i += 1
            continue

        if ch == '"':
            chars.append(ch)
            in_string = False
            i += 1
            continue

        if ch != '\\':
            chars.append(ch)
            i += 1
            continue

        nxt = text[i + 1] if i + 1 < n else ''
        nxt2 = text[i + 2] if i + 2 < n else ''
        if nxt == 'u' and i + 5 < n and all(c in '0123456789abcdefABCDEF' for c in text[i + 2:i + 6]):
            chars.append('\\')
            chars.append('u')
            chars.extend(text[i + 2:i + 6])
            i += 6
            continue
        if nxt in {'"', '\\', '/'}:
            chars.append('\\')
            chars.append(nxt)
            i += 2
            continue
        if nxt in {'b', 'f', 'n', 'r', 't'} and not nxt2.isalpha():
            chars.append('\\')
            chars.append(nxt)
            i += 2
            continue

        chars.append('\\')
        chars.append('\\')
        if nxt:
            chars.append(nxt)
            i += 2
        else:
            i += 1

    return ''.join(chars)


def _load_json_with_repair(text: str):
    try:
        return json.loads(text, strict=False)
    except json.JSONDecodeError:
        repaired = _repair_json_escapes(text)
        if repaired != text:
            try:
                return json.loads(repaired, strict=False)
            except json.JSONDecodeError:
                pass
        raise


def get_json_from_response(text: str):
    stripped = text.strip()
    if not stripped:
        raise ValueError("Empty model response")
    stripped = re.sub(r"^```(?:json)?\s*", "", stripped, flags=re.IGNORECASE)
    stripped = re.sub(r"\s*```$", "", stripped.strip())
    try:
        return _load_json_with_repair(stripped)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", stripped, re.DOTALL)
        if match:
            return _load_json_with_repair(match.group())
        raise


def normalize_script_schema(data: dict) -> dict:
    if not isinstance(data, dict):
        raise TypeError("Revised script must be a JSON object.")

    data.setdefault("title", "")
    data.setdefault("authors", "")
    institutions = data.get("institutions", [])
    if not isinstance(institutions, list):
        institutions = [str(institutions)]
    data["institutions"] = [str(item) for item in institutions]

    sections = data.get("sections", [])
    if not isinstance(sections, list) or not sections:
        raise ValueError("Revised script must contain a non-empty sections array.")

    normalized_sections = []
    for section in sections:
        if not isinstance(section, dict):
            continue
        visual_text = section.get("visual_text") or {}
        if not isinstance(visual_text, dict):
            visual_text = {}
        bullets = visual_text.get("bullets", [])
        normalized_bullets = []
        if isinstance(bullets, list):
            for bullet in bullets:
                if isinstance(bullet, dict):
                    content = str(bullet.get("content", "")).strip()
                else:
                    content = str(bullet).strip()
                if content:
                    normalized_bullets.append({"content": content})
        visual_elements = section.get("visual_elements") or {}
        if not isinstance(visual_elements, dict):
            visual_elements = {}
        normalized_section = {
            "chapter": str(section.get("chapter", "")).strip(),
            "narration": str(section.get("narration", "")).strip(),
            "visual_text": {
                "caption": str(visual_text.get("caption", "")).strip(),
                "bullets": normalized_bullets,
            },
            "visual_elements": {
                "table": visual_elements.get("table", []) if isinstance(visual_elements.get("table", []), list) else [],
                "table_caption": str(visual_elements.get("table_caption", "")).strip(),
                "image_caption": str(visual_elements.get("image_caption", "")).strip(),
                "image_path": [str(item) for item in visual_elements.get("image_path", [])]
                if isinstance(visual_elements.get("image_path", []), list)
                else [],
                "equation": [str(item) for item in visual_elements.get("equation", [])]
                if isinstance(visual_elements.get("equation", []), list)
                else [],
            },
        }
        normalized_sections.append(normalized_section)

    if not normalized_sections:
        raise ValueError("No valid sections remained after normalization.")

    data["sections"] = normalized_sections
    return data


def _normalize_index_list(values) -> list[int]:
    if not isinstance(values, list):
        return []
    result = []
    for value in values:
        try:
            index = int(value)
        except (TypeError, ValueError):
            continue
        if index >= 0:
            result.append(index)
    return sorted(set(result))


def _filter_index_list(values: list[int], count: int) -> tuple[list[int], list[int]]:
    valid: list[int] = []
    dropped: list[int] = []
    for value in values:
        if 0 <= value < count:
            valid.append(value)
        else:
            dropped.append(value)
    return sorted(set(valid)), sorted(set(dropped))


def normalize_change_plan(data: dict) -> dict:
    if not isinstance(data, dict):
        data = {}
    normalized_ops = []
    operations = data.get("operations", [])
    if isinstance(operations, list):
        for item in operations:
            if not isinstance(item, dict):
                continue
            old_idx = item.get("old_slide_index")
            new_idx = item.get("new_slide_index")
            try:
                old_idx = None if old_idx is None else int(old_idx)
            except (TypeError, ValueError):
                old_idx = None
            try:
                new_idx = None if new_idx is None else int(new_idx)
            except (TypeError, ValueError):
                new_idx = None
            normalized_ops.append(
                {
                    "action": str(item.get("action", "")).strip() or "modify",
                    "old_slide_index": old_idx,
                    "new_slide_index": new_idx,
                    "chapter": str(item.get("chapter", "")).strip(),
                    "reason": str(item.get("reason", "")).strip(),
                }
            )
    return {
        "summary": str(data.get("summary", "")).strip(),
        "strategy": str(data.get("strategy", "")).strip() or "local_edit",
        "affected_old_slide_indices": _normalize_index_list(data.get("affected_old_slide_indices", [])),
        "affected_new_slide_indices": _normalize_index_list(data.get("affected_new_slide_indices", [])),
        "operations": normalized_ops,
    }


def sanitize_change_plan(change_plan: dict, old_count: int, new_count: int) -> tuple[dict, dict]:
    sanitized = dict(change_plan or {})
    old_indices, dropped_old = _filter_index_list(
        list(sanitized.get("affected_old_slide_indices", [])),
        old_count,
    )
    new_indices, dropped_new = _filter_index_list(
        list(sanitized.get("affected_new_slide_indices", [])),
        new_count,
    )

    sanitized["affected_old_slide_indices"] = old_indices
    sanitized["affected_new_slide_indices"] = new_indices

    sanitized_ops = []
    dropped_ops = []
    for item in sanitized.get("operations", []):
        if not isinstance(item, dict):
            continue
        op = dict(item)
        old_idx = op.get("old_slide_index")
        if old_idx is not None and not (0 <= old_idx < old_count):
            dropped_ops.append({"chapter": op.get("chapter", ""), "bad_old_slide_index": old_idx})
            op["old_slide_index"] = None
        new_idx = op.get("new_slide_index")
        if new_idx is not None and not (0 <= new_idx < new_count):
            dropped_ops.append({"chapter": op.get("chapter", ""), "bad_new_slide_index": new_idx})
            op["new_slide_index"] = None
        sanitized_ops.append(op)
    sanitized["operations"] = sanitized_ops

    dropped = {
        "affected_old_slide_indices": dropped_old,
        "affected_new_slide_indices": dropped_new,
        "operations": dropped_ops,
    }
    return sanitized, dropped


def normalize_revision_response(data: dict) -> tuple[dict, dict]:
    if not isinstance(data, dict):
        raise TypeError("Revision response must be a JSON object.")

    if "script" in data:
        revised_script = normalize_script_schema(data.get("script", {}))
        change_plan = normalize_change_plan(data.get("change_plan", {}))
        return revised_script, change_plan

    revised_script = normalize_script_schema(data)
    change_plan = normalize_change_plan({})
    return revised_script, change_plan


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def read_text(path: Path) -> str:
    with path.open("r", encoding="utf-8") as handle:
        return handle.read()


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        handle.write(text)


def pipeline_artifact_suffix(model_type: str, slide_backend: str) -> str:
    tts_suffix = "" if model_type == "f5" else f"_{model_type}"
    slide_suffix = "" if slide_backend == "genai" else f"_{slide_backend}"
    return f"{tts_suffix}{slide_suffix}"


def suffix_filename(filename: str, suffix: str) -> str:
    if not suffix:
        return filename
    stem, ext = os.path.splitext(filename)
    return f"{stem}{suffix}{ext}"


def pip_output_name(model_type: str, slide_backend: str, talking_model: str) -> str:
    suffix = pipeline_artifact_suffix(model_type, slide_backend)
    base = "5_pip.mp4" if talking_model == "hallo2" else f"5_pip_{talking_model}.mp4"
    return suffix_filename(base, suffix)


def reset_target_from_source(source_dir: Path, target_dir: Path) -> None:
    if target_dir.exists():
        shutil.rmtree(target_dir)

    def ignore_videos(_dirpath: str, names: list[str]) -> set[str]:
        return {name for name in names if name.lower().endswith(".mp4")}

    shutil.copytree(source_dir, target_dir, ignore=ignore_videos)
    source_script = source_dir / "script.json"
    if not source_script.is_file():
        raise FileNotFoundError(f"Missing source script: {source_script}")
    shutil.copy2(source_script, target_dir / "script.source.json")


def artifact_layout(result_dir: Path, model_type: str, slide_backend: str, talking_model: str) -> dict:
    suffix = pipeline_artifact_suffix(model_type, slide_backend)
    slide_suffix = "" if slide_backend == "genai" else f"_{slide_backend}"
    speech_dir_name = "speech" if not suffix else f"speech{suffix}"
    merge_dir_name = "merge" if not suffix else f"merge{suffix}"
    speech_verify_dir_name = "speech_verify" if not suffix else f"speech_verify{suffix}"
    talking_head_base = "talking_head" if talking_model == "hallo2" else f"talking_head_{talking_model}"
    talking_head_dir_name = talking_head_base if not suffix else f"{talking_head_base}{suffix}"
    return {
        "slide_dir": result_dir / f"slides{slide_suffix}",
        "slide_script_path": result_dir / suffix_filename("slide_script.json", slide_suffix),
        "ppt_path": result_dir / suffix_filename("slides.pptx", slide_suffix),
        "speech_dir": result_dir / speech_dir_name,
        "speech_verify_dir": result_dir / speech_verify_dir_name,
        "speech_verify_path": result_dir / suffix_filename("speech_verify.json", suffix),
        "tts_manifest_path": result_dir / suffix_filename("tts_plan.json", suffix),
        "merge_dir": result_dir / merge_dir_name,
        "merge_stage1_path": result_dir / suffix_filename("1_merge.mp4", suffix),
        "merge_stage2_path": result_dir / suffix_filename("2_merge.mp4", suffix),
        "merge_stage3_path": result_dir / suffix_filename("3_merge.mp4", suffix),
        "cursor_path": result_dir / suffix_filename("cursor.json", suffix),
        "cursor_mid_path": result_dir / suffix_filename("cursor_mid.json", suffix),
        "talking_head_dir": result_dir / talking_head_dir_name,
        "pip_output": result_dir / pip_output_name(model_type, slide_backend, talking_model),
    }


def _section_signature(section: dict) -> str:
    return json.dumps(section, ensure_ascii=False, sort_keys=True)


def infer_change_plan(source_script: dict, revised_script: dict, model_change_plan: dict) -> dict:
    old_sections = source_script.get("sections", [])
    new_sections = revised_script.get("sections", [])
    old_count = len(old_sections)
    new_count = len(new_sections)
    model_change_plan, dropped = sanitize_change_plan(model_change_plan, old_count, new_count)
    if (
        dropped["affected_old_slide_indices"]
        or dropped["affected_new_slide_indices"]
        or dropped["operations"]
    ):
        print("[WARN] Dropped out-of-range change-plan indices:", dropped)
    min_count = min(old_count, new_count)

    diff_indices = [idx for idx in range(min_count) if _section_signature(old_sections[idx]) != _section_signature(new_sections[idx])]
    length_changed = old_count != new_count

    if length_changed:
        first_changed = min(diff_indices) if diff_indices else min_count
        affected_old = list(range(first_changed, old_count))
        affected_new = list(range(first_changed, new_count))
        diff_plan = {
            "summary": f"Slides changed from index {first_changed} due to content/length shift.",
            "strategy": "rewrite_suffix",
            "affected_old_slide_indices": affected_old,
            "affected_new_slide_indices": affected_new,
            "operations": [],
        }
    else:
        diff_plan = {
            "summary": f"{len(diff_indices)} slides changed.",
            "strategy": "local_edit",
            "affected_old_slide_indices": diff_indices,
            "affected_new_slide_indices": diff_indices,
            "operations": [],
        }

    if not model_change_plan:
        return diff_plan

    merged_old = sorted(set(diff_plan["affected_old_slide_indices"]) | set(model_change_plan.get("affected_old_slide_indices", [])))
    merged_new = sorted(set(diff_plan["affected_new_slide_indices"]) | set(model_change_plan.get("affected_new_slide_indices", [])))
    strategy = model_change_plan.get("strategy") or diff_plan["strategy"]

    if strategy == "rewrite_suffix" or length_changed:
        candidates = merged_old + merged_new
        first = min(candidates) if candidates else 0
        merged_old = list(range(first, old_count))
        merged_new = list(range(first, new_count))
        strategy = "rewrite_suffix"

    return {
        "summary": model_change_plan.get("summary") or diff_plan["summary"],
        "strategy": strategy,
        "affected_old_slide_indices": merged_old,
        "affected_new_slide_indices": merged_new,
        "operations": model_change_plan.get("operations", []),
    }


def invalidate_stage1_outputs(layout: dict, affected_old: list[int], affected_new: list[int], old_count: int, new_count: int, slide_backend: str) -> None:
    if slide_backend != "genai":
        for path in (layout["slide_dir"],):
            if path.exists():
                shutil.rmtree(path)
        for path in (layout["slide_script_path"], layout["ppt_path"]):
            if path.exists():
                path.unlink()
        return

    slide_dir = layout["slide_dir"]
    slide_dir.mkdir(parents=True, exist_ok=True)
    impacted = sorted(set(affected_old) | set(affected_new) | set(range(new_count, old_count)))
    for idx in impacted:
        for path in slide_dir.glob(f"final_{idx}*"):
            if path.is_file():
                path.unlink()
    eval_path = slide_dir / "eval.json"
    if eval_path.exists():
        eval_path.unlink()


def load_video_gen_module(repo_root: Path):
    repo_root_str = str(repo_root)
    if repo_root_str not in sys.path:
        sys.path.insert(0, repo_root_str)
    import video_gen  # type: ignore

    return video_gen


def _trim_indexed_files(directory: Path, extension: str, keep_count: int) -> None:
    if not directory.exists():
        return
    for path in directory.iterdir():
        if not path.is_file() or path.suffix != extension:
            continue
        stem = path.stem
        try:
            idx = int(stem)
        except ValueError:
            continue
        if idx >= keep_count:
            path.unlink()


def invalidate_stage2_inputs(
    layout: dict,
    new_count: int,
    old_count: int,
    model_type: str,
) -> None:
    """Clean stage-2 artifacts that would otherwise leak old state into the new run.

    Always:
      - Drop tts_plan.json (would be read by s2pro/innovative on a full stage-2 run).
      - Drop speech_verify.json + speech_verify/ (stage 3 input; safer to rebuild).
      - Trim speech/*.wav for idx >= new_count (only the wav files; affected slots
        in [0, new_count) are overwritten by the actual TTS step).

    For non-f5 backends the speech_dir itself is not pre-truncated below new_count
    because innovative/s2pro write all idx in [0, new_count) anyway.
    """
    tts_manifest_path = layout["tts_manifest_path"]
    if tts_manifest_path.exists():
        tts_manifest_path.unlink()

    speech_verify_path = layout["speech_verify_path"]
    if speech_verify_path.exists():
        speech_verify_path.unlink()

    speech_verify_dir = layout["speech_verify_dir"]
    if speech_verify_dir.exists():
        shutil.rmtree(speech_verify_dir)

    speech_dir = layout["speech_dir"]
    if new_count < old_count:
        _trim_indexed_files(speech_dir, ".wav", new_count)


def regenerate_f5_subset(
    repo_root: Path,
    revised_script: dict,
    affected_new: list[int],
    layout: dict,
    saved_args: dict,
    new_count: int,
    old_count: int,
) -> None:
    video_gen = load_video_gen_module(repo_root)
    speech_dir = layout["speech_dir"]
    speech_dir.mkdir(parents=True, exist_ok=True)

    if new_count < old_count:
        _trim_indexed_files(speech_dir, ".wav", new_count)

    if not affected_new:
        return

    ref_text = saved_args.get("ref_text")
    total_ref_text = ref_text
    if total_ref_text is None:
        total_ref_text, _ = video_gen.resolve_f5_ref_text(
            saved_args["ref_audio"],
            ref_text,
            ref_lang=saved_args.get("tts_ref_lang", "en"),
            allow_asr_downloads=bool(saved_args.get("tts_allow_asr_downloads", False)),
        )
    f5tts, _ = video_gen._get_f5_tts_model()

    sentences = [revised_script["sections"][idx]["narration"] for idx in affected_new]
    for slide_idx, sentence in zip(affected_new, sentences):
        out_path = speech_dir / f"{slide_idx}.wav"
        video_gen.inference_f5(
            sentence,
            str(out_path),
            saved_args["ref_audio"],
            total_ref_text,
            seed=video_gen._seed_for_slide(saved_args.get("tts_seed", 42), slide_idx),
            f5tts=f5tts,
        )


def regenerate_tts_subset(
    repo_root: Path,
    revised_script: dict,
    affected_new: list[int],
    layout: dict,
    saved_args: dict,
    new_count: int,
    old_count: int,
) -> bool:
    model_type = str(saved_args.get("model_type", "f5"))
    if model_type == "f5":
        regenerate_f5_subset(
            repo_root,
            revised_script,
            affected_new,
            layout,
            saved_args,
            new_count=new_count,
            old_count=old_count,
        )
        return True
    return False


def invalidate_downstream_outputs(layout: dict, affected_new: list[int], affected_old: list[int]) -> None:
    for path in (
        layout["merge_stage1_path"],
        layout["merge_stage2_path"],
        layout["merge_stage3_path"],
        layout["cursor_path"],
        layout["cursor_mid_path"],
        layout["pip_output"],
    ):
        if path.exists():
            path.unlink()

    if layout["merge_dir"].exists():
        shutil.rmtree(layout["merge_dir"])

    talking_head_dir = layout["talking_head_dir"]
    for idx in sorted(set(affected_old) | set(affected_new)):
        slide_dir = talking_head_dir / str(idx)
        if slide_dir.exists():
            shutil.rmtree(slide_dir)


def load_paper_markdown(source_dir: Path, char_limit: int = PAPER_MD_CHAR_LIMIT) -> tuple[str, bool]:
    paper_path = source_dir / "pdf_content" / "paper.md"
    if not paper_path.is_file():
        raise FileNotFoundError(f"Missing paper markdown: {paper_path}")
    text = read_text(paper_path)
    if len(text) > char_limit:
        return text[:char_limit] + "\n\n[TRUNCATED]", True
    return text, False


def build_revision_prompt(
    script_payload: dict,
    revision_request: str,
    speech_length: int,
    paper_markdown: str,
    paper_truncated: bool,
) -> str:
    section_count = len(script_payload.get("sections", []))
    truncation_note = (
        " (The paper markdown was truncated to fit the prompt budget; rely on the visible portion only.)"
        if paper_truncated
        else ""
    )
    return (
        "Revise the existing academic video `script.json` according to the revision request below, "
        "and explicitly indicate which slides need to be modified or added and which slide index ranges are affected.\n\n"
        "Requirements:\n"
        f"- The current script has about {section_count} sections and targets roughly {speech_length} minutes; "
        "keep the total duration close to this target.\n"
        "- Prefer local edits to existing sections; only add a new section when truly necessary.\n"
        "- In addition to `script`, output a `change_plan` that marks the affected old/new slide indices.\n"
        "- Preserve the full field structure, especially `sections`, `visual_text`, and `visual_elements`.\n"
        "- `table`, `image_path`, and `equation` must always be arrays.\n"
        "- Ground every new fact in the provided paper markdown; do not invent content that is not supported by it.\n"
        "- Return JSON only; no commentary.\n\n"
        "Revision request:\n"
        f"{revision_request.strip()}\n\n"
        f"Original paper markdown (source of truth for paper facts){truncation_note}:\n"
        f"{paper_markdown}\n\n"
        "Current script.json:\n"
        f"{json.dumps(script_payload, ensure_ascii=False, indent=2)}"
    )


def create_json_chat_completion(
    client: OpenAI,
    model: str,
    messages: list[dict],
    temperature: float,
    max_tokens: int,
):
    kwargs = {
        "model": model,
        "stream": False,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "messages": messages,
    }
    try:
        return client.chat.completions.create(
            response_format={"type": "json_object"},
            **kwargs,
        )
    except TypeError:
        return client.chat.completions.create(**kwargs)
    except Exception as exc:
        if "response_format" not in str(exc):
            raise
        return client.chat.completions.create(**kwargs)


def request_repaired_revision_json(
    client: OpenAI,
    model: str,
    malformed_response: str,
    parse_error: Exception,
) -> str:
    repair_prompt = (
        "The previous assistant response was intended to be valid JSON for the required revision schema, "
        "but it failed to parse. Repair it into valid JSON only.\n\n"
        f"Parser error: {parse_error}\n\n"
        "Requirements:\n"
        "- Return JSON only. No prose or markdown fences.\n"
        "- Preserve the original content and structure as much as possible.\n"
        "- Keep the top-level `change_plan` and `script` fields.\n"
        "- Keep every array-valued field as an array.\n"
        "- Only fix JSON validity issues; do not invent new paper facts.\n\n"
        "Malformed response:\n"
        f"{malformed_response}"
    )
    repair_response = create_json_chat_completion(
        client=client,
        model=model,
        temperature=0,
        max_tokens=16384,
        messages=[
            {"role": "system", "content": REVISION_SYSTEM_PROMPT},
            {"role": "user", "content": repair_prompt},
        ],
    )
    return _response_to_text(repair_response)


def revise_script(
    client: OpenAI,
    model: str,
    script_payload: dict,
    revision_request: str,
    speech_length: int,
    paper_markdown: str,
    paper_truncated: bool,
) -> tuple[dict, str]:
    prompt = build_revision_prompt(
        script_payload,
        revision_request,
        speech_length,
        paper_markdown,
        paper_truncated,
    )
    response = create_json_chat_completion(
        client=client,
        model=model,
        temperature=0.1,
        max_tokens=16384,
        messages=[
            {"role": "system", "content": REVISION_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
    )
    candidate_text = _response_to_text(response)
    Path("/tmp/revision_debug_raw_response.txt").write_text(candidate_text, encoding="utf-8")

    for repair_round in range(3):
        try:
            revised_payload, change_plan = normalize_revision_response(get_json_from_response(candidate_text))
            return {"script": revised_payload, "change_plan": change_plan}, candidate_text
        except (json.JSONDecodeError, TypeError, ValueError) as exc:
            if repair_round >= 2:
                raise
            print(f"[WARN] Revision response parse attempt {repair_round + 1} failed; requesting JSON repair: {exc}")
            candidate_text = request_repaired_revision_json(client, model, candidate_text, exc)
            Path(f"/tmp/revision_debug_repair_{repair_round + 1}.txt").write_text(candidate_text, encoding="utf-8")

    raise RuntimeError("Revision response repair loop exhausted unexpectedly.")


def load_saved_args(source_dir: Path) -> dict:
    args_path = source_dir / "video_gen.py" / "args.json"
    if not args_path.is_file():
        raise FileNotFoundError(f"Missing saved args: {args_path}")
    return read_json(args_path)


def build_video_gen_command(
    repo_root: Path,
    target_dir: Path,
    saved_args: dict,
    run_args: argparse.Namespace,
) -> list[str]:
    cfg = dict(saved_args)
    cmd = [sys.executable, "video_gen.py"]

    image_models = cfg.get("image_generate_model") or []
    if isinstance(image_models, str):
        image_models = [image_models]
    if image_models:
        cmd.extend(["--image_generate_model", *[str(item) for item in image_models]])

    for key in ("style_model", "judge_model", "script_model", "slide_backend", "script_prompt_path"):
        value = cfg.get(key)
        if value:
            cmd.extend([f"--{key}", str(value)])

    ppt_export_dpi = cfg.get("ppt_export_dpi")
    if ppt_export_dpi is not None:
        cmd.extend(["--ppt_export_dpi", str(ppt_export_dpi)])

    cmd.extend(["--result_dir", str(target_dir)])
    cmd.extend(["--speech_length", str(cfg.get("speech_length", 5))])

    paper_pdf = cfg.get("paper_pdf")
    paper_latex_root = cfg.get("paper_latex_root")
    if paper_pdf:
        cmd.extend(["--paper-pdf", str(paper_pdf)])
    elif paper_latex_root:
        cmd.extend(["--paper-latex-root", str(paper_latex_root)])
    else:
        raise ValueError("Saved args do not contain paper_pdf or paper_latex_root.")

    for key in (
        "speaker",
        "ref_img",
        "ref_audio",
        "ref_text",
        "tts_ref_lang",
        "tts_lexicon_path",
        "ui_tars_model_path",
        "model_type",
        "talking_model",
        "liveportrait_root",
        "liveportrait_python",
        "liveportrait_script",
        "ditto_root",
        "ditto_python",
        "ditto_script",
        "ditto_data_root",
        "ditto_cfg_pkl",
    ):
        value = cfg.get(key)
        if value:
            cmd.extend([f"--{key}", str(value)])

    gpu_list = cfg.get("gpu_list", [0])
    if isinstance(gpu_list, list) and gpu_list:
        cmd.extend(["--gpu_list", ",".join(str(item) for item in gpu_list)])

    for key in (
        "cursor_processes_per_gpu",
        "cursor_alignment_processes_per_gpu",
        "talking_processes_per_gpu",
        "tts_seed",
    ):
        value = cfg.get(key)
        if value is not None:
            cmd.extend([f"--{key}", str(value)])

    if cfg.get("tts_disable_auto_lexicon"):
        cmd.append("--tts_disable_auto_lexicon")
    if cfg.get("tts_allow_asr_downloads"):
        cmd.append("--tts_allow_asr_downloads")
    if cfg.get("no_style"):
        cmd.append("--no_style")

    # Credentials and service addresses are inherited from the environment.
    return cmd


def iter_paper_dirs(data_root: Path, item_glob: str):
    for path in sorted(data_root.glob(item_glob)):
        if path.is_dir():
            yield path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Revise script.json with GPT-4.1 and regenerate downstream artifacts.")
    parser.add_argument("--data_root", default="data")
    parser.add_argument("--item_glob", default="*")
    parser.add_argument("--source_variant", default="video")
    parser.add_argument("--target_variant", default="video_revision")
    prompt_group = parser.add_mutually_exclusive_group(required=True)
    prompt_group.add_argument("--revision_prompt", help="Chinese or English instruction describing what to change.")
    prompt_group.add_argument("--revision_prompt_file", help="Path to a UTF-8 text file containing the revision instruction.")
    parser.add_argument("--model", default="gpt-4.1")
    parser.add_argument("--openai_base_url", default=os.environ.get("OPENAI_BASE_URL"))
    parser.add_argument("--openai_api_key", default=os.environ.get("OPENAI_API_KEY"))
    parser.add_argument("--skip_existing_final", action="store_true")
    return parser.parse_args()


def parse_revision_prompt_blocks(text: str) -> dict[str, str]:
    blocks = [block.strip() for block in text.split("\n\n") if block.strip()]
    prompt_map: dict[str, str] = {}
    for block in blocks:
        lines = [line.rstrip() for line in block.splitlines() if line.strip()]
        if len(lines) < 2:
            continue
        paper_name = lines[0].strip()
        prompt_body = "\n".join(lines[1:]).strip()
        if not paper_name or not prompt_body:
            continue
        if paper_name in prompt_map:
            raise ValueError(f"Duplicate revision prompt entry for paper: {paper_name}")
        prompt_map[paper_name] = prompt_body
    return prompt_map


def resolve_revision_prompt(args: argparse.Namespace) -> tuple[str | None, str | None, dict[str, str] | None]:
    prompt_file = args.revision_prompt_file
    if prompt_file:
        prompt_path = Path(prompt_file).expanduser().resolve()
        if not prompt_path.is_file():
            raise FileNotFoundError(f"Revision prompt file not found: {prompt_path}")
        revision_prompt = read_text(prompt_path).strip()
        prompt_file = str(prompt_path)
        prompt_map = parse_revision_prompt_blocks(revision_prompt)
        if prompt_map:
            return None, prompt_file, prompt_map
    else:
        revision_prompt = (args.revision_prompt or "").strip()
        prompt_file = None

    if not revision_prompt:
        raise ValueError("Revision prompt is empty.")

    return revision_prompt, prompt_file, None


def select_revision_prompt(paper_name: str, shared_prompt: str | None, prompt_map: dict[str, str] | None) -> str:
    if prompt_map is None:
        if shared_prompt is None:
            raise ValueError("Shared revision prompt is missing.")
        return shared_prompt
    try:
        return prompt_map[paper_name]
    except KeyError as exc:
        raise KeyError(f"No revision prompt entry found for paper: {paper_name}") from exc


def main() -> int:
    args = parse_args()
    for name in ("openai_api_key", "openai_base_url"):
        value = getattr(args, name)
        if value:
            os.environ[name.upper()] = value
    repo_root = Path(__file__).resolve().parent
    data_root = Path(args.data_root).resolve()
    if not data_root.is_dir():
        raise NotADirectoryError(f"Data root not found: {data_root}")

    if not args.openai_api_key:
        raise ValueError("OPENAI API key is required.")

    shared_revision_prompt, revision_prompt_file, revision_prompt_map = resolve_revision_prompt(args)
    client = OpenAI(api_key=args.openai_api_key, base_url=args.openai_base_url)

    success = 0
    skipped = 0
    failed = 0

    for paper_dir in iter_paper_dirs(data_root, args.item_glob):
        source_dir = paper_dir / args.source_variant
        target_dir = paper_dir / args.target_variant

        print(f"\n[PROCESS] {paper_dir.name}")
        try:
            if source_dir.resolve() == target_dir.resolve():
                raise ValueError("source_variant and target_variant point to the same directory.")

            try:
                paper_revision_prompt = select_revision_prompt(
                    paper_dir.name,
                    shared_revision_prompt,
                    revision_prompt_map,
                )
            except KeyError as exc:
                print(f"[SKIP missing prompt] {paper_dir.name}: {exc}")
                skipped += 1
                continue

            saved_args = load_saved_args(source_dir)
            talking_model = str(saved_args.get("talking_model", "hallo2"))
            model_type = str(saved_args.get("model_type", "f5"))
            slide_backend = str(saved_args.get("slide_backend", "genai"))
            final_output_name = pip_output_name(model_type, slide_backend, talking_model)
            final_output_path = target_dir / final_output_name

            if args.skip_existing_final and final_output_path.is_file() and final_output_path.stat().st_size > 0:
                print(f"[SKIP final exists] {final_output_path}")
                skipped += 1
                continue

            reset_target_from_source(source_dir, target_dir)
            layout = artifact_layout(target_dir, model_type, slide_backend, talking_model)
            source_script = read_json(source_dir / "script.json")
            paper_markdown, paper_truncated = load_paper_markdown(source_dir)
            revision_result, raw_response = revise_script(
                client=client,
                model=args.model,
                script_payload=source_script,
                revision_request=paper_revision_prompt,
                speech_length=int(saved_args.get("speech_length", 5)),
                paper_markdown=paper_markdown,
                paper_truncated=paper_truncated,
            )
            revised_script = revision_result["script"]
            model_change_plan = revision_result["change_plan"]
            effective_change_plan = infer_change_plan(source_script, revised_script, model_change_plan)
            affected_old = effective_change_plan["affected_old_slide_indices"]
            affected_new = effective_change_plan["affected_new_slide_indices"]
            old_count = len(source_script.get("sections", []))
            new_count = len(revised_script.get("sections", []))

            if not affected_old and not affected_new and len(source_script.get("sections", [])) == len(revised_script.get("sections", [])):
                print("[SKIP no script change detected]")
                skipped += 1
                continue

            write_json(target_dir / "script.json", revised_script)
            write_text(target_dir / "revision_request.txt", paper_revision_prompt + "\n")
            write_text(target_dir / "script_revision_response.txt", raw_response.strip() + "\n")
            write_json(
                target_dir / "script_revision_meta.json",
                {
                    "source_dir": str(source_dir),
                    "target_dir": str(target_dir),
                    "model": args.model,
                    "revision_prompt_file": revision_prompt_file,
                    "change_plan_from_model": model_change_plan,
                    "effective_change_plan": effective_change_plan,
                },
            )

            invalidate_stage1_outputs(layout, affected_old, affected_new, old_count, new_count, slide_backend)
            invalidate_stage2_inputs(layout, new_count=new_count, old_count=old_count, model_type=model_type)

            cmd = build_video_gen_command(repo_root=repo_root, target_dir=target_dir, saved_args=saved_args, run_args=args)

            stage1_cmd = cmd + ["--stages", "1"]
            print("[RUN stage1]", " ".join(stage1_cmd))
            subprocess.run(stage1_cmd, cwd=repo_root, check=True)

            if not regenerate_tts_subset(
                repo_root,
                revised_script,
                affected_new,
                layout,
                saved_args,
                new_count=new_count,
                old_count=old_count,
            ):
                stage2_cmd = cmd + ["--stages", "2"]
                print("[RUN stage2 full]", " ".join(stage2_cmd))
                subprocess.run(stage2_cmd, cwd=repo_root, check=True)

            invalidate_downstream_outputs(layout, affected_new, affected_old)

            for stage in ("3", "4", "5"):
                stage_cmd = cmd + ["--stages", stage]
                print(f"[RUN stage{stage}]", " ".join(stage_cmd))
                subprocess.run(stage_cmd, cwd=repo_root, check=True)
            success += 1
        except Exception as exc:
            print(f"[FAIL] {paper_dir.name}: {exc}")
            failed += 1

    print(f"\nDone. success={success}, skipped={skipped}, failed={failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
