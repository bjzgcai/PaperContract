# Author: jingqiwu2020@163.com
import ast
import re
import tempfile
import os
import cv2
import pdb
import json
import time
import torch
import string
import subprocess
from os import path
import multiprocessing as mp
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from transformers import pipeline
from ui_tars.action_parser import parse_action_to_structure_output

import whisperx
from whisperx import load_audio
from whisperx.alignment import align
from src.subtitle_render import build_text_timing_segments, load_speech_verification_manifest


def draw_red_dots_on_image(image_path, point, radius: int = 5) -> None:
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Image not found at path: {image_path}")
    red = (0, 0, 255)
    x, y = int(point[0]), int(point[1])
    cv2.circle(image, (x, y), radius, red, thickness=-1)
    cv2.imwrite("output.jpg", image)

def parse_script(script_text):
    pages = script_text.strip().split("###\n")
    result = []
    for page in pages:
        if not page.strip(): continue
        lines = page.strip().split("\n")
        page_data = []
        for line in lines:
            if "|" not in line:
                continue
            text, cursor = line.split("|", 1)
            page_data.append([text.strip(), cursor.strip()])
        result.append(page_data)
    return result


_worker_pipe = None
_whisper_model = None
_align_model = None
_align_metadata = None
DEFAULT_UI_TARS_MODEL = "ByteDance-Seed/UI-TARS-1.5-7B"
DEFAULT_UI_TARS_CACHE_DIR = path.join(
    os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")),
    "hub",
    "models--ByteDance-Seed--UI-TARS-1.5-7B",
)
_MATERIALIZED_UI_TARS_SNAPSHOTS = {}
UI_TARS_ACTION_NAMES = (
    "click",
    "left_single",
    "left_double",
    "right_single",
    "hover",
    "scroll",
    "drag",
    "select",
    "type",
    "press",
    "keydown",
    "keyup",
    "release",
    "hotkey",
    "finished",
)
UI_TARS_ACTION_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(name) for name in UI_TARS_ACTION_NAMES) + r")\s*\(",
    re.IGNORECASE,
)


def _resolve_flattened_cache_pointer(file_path):
    if os.path.islink(file_path) or not os.path.isfile(file_path) or os.path.getsize(file_path) > 512:
        return file_path
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            pointer = f.read().strip()
    except (OSError, UnicodeDecodeError):
        return file_path
    if not pointer or os.path.isabs(pointer) or "\n" in pointer:
        return file_path
    resolved = path.realpath(path.join(path.dirname(file_path), pointer))
    return resolved if os.path.isfile(resolved) else file_path


def _materialize_flattened_snapshot(snapshot_path):
    config_path = path.join(snapshot_path, "config.json")
    if _resolve_flattened_cache_pointer(config_path) == config_path:
        return snapshot_path
    if snapshot_path in _MATERIALIZED_UI_TARS_SNAPSHOTS:
        return _MATERIALIZED_UI_TARS_SNAPSHOTS[snapshot_path]

    materialized = tempfile.mkdtemp(prefix="paper2video-ui-tars-")
    for root, dirs, files in os.walk(snapshot_path):
        relative_root = path.relpath(root, snapshot_path)
        target_root = materialized if relative_root == "." else path.join(materialized, relative_root)
        os.makedirs(target_root, exist_ok=True)
        for directory in dirs:
            os.makedirs(path.join(target_root, directory), exist_ok=True)
        for filename in files:
            source = _resolve_flattened_cache_pointer(path.join(root, filename))
            os.symlink(source, path.join(target_root, filename))
    _MATERIALIZED_UI_TARS_SNAPSHOTS[snapshot_path] = materialized
    return materialized


def resolve_ui_tars_model_path(model_path=None):
    candidate = model_path or os.environ.get("UI_TARS_MODEL_PATH") or DEFAULT_UI_TARS_CACHE_DIR
    if not candidate:
        return DEFAULT_UI_TARS_MODEL

    if os.path.isfile(path.join(candidate, "config.json")):
        return _materialize_flattened_snapshot(candidate)

    refs_main = path.join(candidate, "refs", "main")
    if os.path.isfile(refs_main):
        with open(refs_main, "r", encoding="utf-8") as f:
            revision = f.read().strip()
        snapshot_path = path.join(candidate, "snapshots", revision)
        if os.path.isfile(path.join(snapshot_path, "config.json")):
            return _materialize_flattened_snapshot(snapshot_path)

    snapshots_dir = path.join(candidate, "snapshots")
    if os.path.isdir(snapshots_dir):
        snapshot_names = sorted(
            name for name in os.listdir(snapshots_dir)
            if os.path.isfile(path.join(snapshots_dir, name, "config.json"))
        )
        if snapshot_names:
            return _materialize_flattened_snapshot(path.join(snapshots_dir, snapshot_names[-1]))

    return candidate


def preload_ui_tars_pipeline(model_path=None):
    resolved_model_path = resolve_ui_tars_model_path(model_path)
    local_only = os.path.exists(resolved_model_path)
    print(f"[UI-TARS] Preloading model from: {resolved_model_path}")
    preload_pipe = pipeline(
        "image-text-to-text",
        model=resolved_model_path,
        local_files_only=local_only,
    )
    del preload_pipe
    return resolved_model_path


def _worker_init(gpu_id, model_path=None, init_time_queue=None):
    global _worker_pipe
    import torch
    t0 = time.time()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    torch.cuda.set_device(0)
    resolved_model_path = resolve_ui_tars_model_path(model_path)
    _worker_pipe = pipeline(
        "image-text-to-text",
        model=resolved_model_path,
        local_files_only=os.path.exists(resolved_model_path),
        device=0,
    )
    if init_time_queue is not None:
        init_time_queue.put(time.time() - t0)

def _build_cursor_prompt(instruction, strict=False):
    prompt = (
        "You are a GUI agent. You are given a task and your action history, with screenshots. "
        "You must to perform the next action to complete the task.\n\n"
        "## Output Format\n\n"
        "Action: click(point='<point>x y</point>')\n\n"
        "## Action Space\n"
        "click(point='<point>x y</point>')\n\n"
        f"## User Instruction {instruction}"
    )
    if strict:
        prompt += (
            "\n\nReturn exactly one line that starts with `Action:`. "
            "Do not include explanations, markdown fences, or extra text."
        )
    return prompt


def _extract_ui_tars_response_content(result):
    generated = result.get("generated_text")
    if isinstance(generated, list):
        for item in reversed(generated):
            if isinstance(item, dict) and isinstance(item.get("content"), str):
                return item["content"]
        if generated:
            return str(generated[-1])
        return ""
    if isinstance(generated, str):
        return generated
    return str(generated or "")


def _strip_markdown_fences(text):
    text = text.strip()
    text = re.sub(r"^```[\w+-]*\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _extract_first_action_call(text):
    text = _strip_markdown_fences(text)
    match = UI_TARS_ACTION_PATTERN.search(text)
    if not match:
        return None

    start_idx = match.start()
    open_idx = text.find("(", match.start())
    depth = 0
    quote = None
    escaped = False
    for idx in range(open_idx, len(text)):
        char = text[idx]
        if quote:
            if escaped:
                escaped = False
                continue
            if char == "\\":
                escaped = True
                continue
            if char == quote:
                quote = None
            continue
        if char in ("'", '"'):
            quote = char
            continue
        if char == "(":
            depth += 1
            continue
        if char == ")":
            depth -= 1
            if depth == 0:
                return text[start_idx:idx + 1].strip()

    return text[start_idx:].strip()


def _normalize_ui_tars_response(text):
    text = _strip_markdown_fences(text).replace("\r\n", "\n").strip()
    if not text:
        return text
    if "Action:" in text:
        return text

    action_call = _extract_first_action_call(text)
    if action_call:
        return f"Action: {action_call}"
    return text


def _extract_point_from_actions(parsed_actions, image_width, image_height):
    for action in parsed_actions:
        action_inputs = action.get("action_inputs", {})
        for key in ("start_box", "end_box"):
            box = action_inputs.get(key)
            if not box:
                continue
            coords = ast.literal_eval(str(box))
            if len(coords) == 4:
                x1, y1, x2, y2 = coords
            elif len(coords) == 2:
                x1, y1 = coords
                x2, y2 = coords
            else:
                continue
            x = float((x1 + x2) / 2) * image_width
            y = float((y1 + y2) / 2) * image_height
            return x, y
    raise ValueError("Parsed action does not contain a usable point")


def _infer_cursor_once(pipe, instruction, image_path, strict=False):
    prompt = _build_cursor_prompt(instruction, strict=strict)
    messages = [{
        "role": "user",
        "content": [
            {"type": "image", "url": image_path},
            {"type": "text", "text": prompt},
        ],
    }]
    result = pipe(text=messages)[0]
    response = _extract_ui_tars_response_content(result)
    normalized_response = _normalize_ui_tars_response(response)
    return prompt, response, normalized_response


def infer_cursor(instruction, image_path, device):
    pipe = _worker_pipe
    print("running on {}".format(device))

    ori_image = cv2.imread(image_path)
    if ori_image is None:
        raise FileNotFoundError(f"Image not found at path: {image_path}")
    original_image_height, original_image_width = ori_image.shape[:2]

    token_parts = []
    last_error = None
    for strict in (False, True):
        prompt, response, normalized_response = _infer_cursor_once(
            pipe,
            instruction,
            image_path,
            strict=strict,
        )
        token_parts.append(prompt + response)
        try:
            parsed_dict = parse_action_to_structure_output(
                normalized_response,
                factor=1000,
                origin_resized_height=original_image_height,
                origin_resized_width=original_image_width,
                model_type="qwen25vl"
            )
            point = _extract_point_from_actions(
                parsed_dict,
                image_width=original_image_width,
                image_height=original_image_height,
            )
            return point, "\n".join(token_parts)
        except Exception as exc:
            last_error = exc
            attempt_name = "strict retry" if strict else "initial attempt"
            print(
                f"[UI-TARS] Failed to parse {attempt_name} for instruction={instruction!r}: {exc}. "
                f"Raw response={response!r}. Normalized response={normalized_response!r}"
            )

    fallback_point = (original_image_width // 2, original_image_height // 2)
    print(
        f"[UI-TARS] Falling back to image center for instruction={instruction!r} "
        f"after parse failures: {last_error}"
    )
    return fallback_point, "\n".join(token_parts)


def _run_infer_pool_for_gpu(gpu_id, tasks, processes_per_gpu=1, ui_tars_model_path=None):
    ctx = mp.get_context("spawn")
    worker_count = max(1, min(processes_per_gpu, len(tasks))) if tasks else 1
    init_time_queue = ctx.Queue()
    with ctx.Pool(
        processes=worker_count,
        initializer=_worker_init,
        initargs=(gpu_id, ui_tars_model_path, init_time_queue),
    ) as pool:
        results = pool.map(infer, tasks)
    init_times = []
    while not init_time_queue.empty():
        init_times.append(init_time_queue.get_nowait())
    return results, max(init_times) if init_times else 0.0


def _run_infer_pool(task_list, gpu_list, processes_per_gpu=1, ui_tars_model_path=None):
    """Run infer tasks grouped by GPU, each GPU pool loads model once via initializer."""
    gpu_list = gpu_list or [0]
    gpu_tasks = defaultdict(list)
    for task in task_list:
        gpu_id = task[5]
        gpu_tasks[gpu_id].append(task)

    all_results = []
    gpu_model_load_times = {}
    with ThreadPoolExecutor(max_workers=len(gpu_list)) as executor:
        future_to_gpu = {
            executor.submit(
                _run_infer_pool_for_gpu,
                gpu_id,
                tasks,
                processes_per_gpu,
                ui_tars_model_path,
            ): gpu_id
            for gpu_id in gpu_list
            for tasks in [gpu_tasks.get(gpu_id, [])]
            if tasks
        }
        for future in as_completed(future_to_gpu):
            gpu_id = future_to_gpu[future]
            try:
                results, model_load_time = future.result()
                all_results.extend(results)
                gpu_model_load_times[gpu_id] = model_load_time
            except Exception as exc:
                raise RuntimeError(f"Cursor worker on GPU {gpu_id} failed: {exc}") from exc

    # restore original order by (slide, sentence)
    all_results.sort(key=lambda r: (r["slide"], r["sentence"]))
    return all_results, max(gpu_model_load_times.values()) if gpu_model_load_times else 0.0


def infer(args):
    slide_idx, sentence_idx, prompt, cursor_prompt, image_path, gpu_id = args
    point, token = infer_cursor(cursor_prompt, image_path, device="cuda:{}".format(str(gpu_id)))
    result = {'slide': slide_idx, 'sentence': sentence_idx, 'speech_text': prompt, 'cursor_prompt': cursor_prompt, 'cursor': point, 'token': token}
    return result

def clean_text(text):
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    return text

def get_audio_length(audio_path):
    command = ["ffmpeg", "-i", audio_path]
    result = subprocess.run(command, stderr=subprocess.PIPE, text=True)
    for line in result.stderr.splitlines():
        if "Duration" in line:
            duration_str = line.split("Duration:")[1].split(",")[0].strip()
            hours, minutes, seconds = map(float, duration_str.split(":"))
            return hours * 3600 + minutes * 60 + seconds
    return 0

def _evenly_split_timesteps(subtitles, audio_length):
    if not subtitles:
        return []
    step = audio_length / max(len(subtitles), 1)
    result = []
    for idx, sentence in enumerate(subtitles):
        result.append({
            "start": idx * step,
            "end": (idx + 1) * step,
            "text": sentence,
        })
    result[0]["start"] = 0
    result[-1]["end"] = audio_length
    return result

def _resolve_word_time(words, index, preferred_keys):
    if not words:
        return None

    index = max(0, min(index, len(words) - 1))
    search_order = list(range(index, len(words))) + list(range(index - 1, -1, -1))
    for candidate_idx in search_order:
        word_info = words[candidate_idx]
        for key in preferred_keys:
            value = word_info.get(key)
            if value is not None:
                return value
    return None

def timesteps(subtitles, aligned_result, audio_path):
    aligned_words_in_order = []
    for idx, segment in enumerate(aligned_result["segments"]):
        aligned_words_in_order.extend(segment["words"])
    audio_length = get_audio_length(audio_path)
    if not aligned_words_in_order:
        return _evenly_split_timesteps(subtitles, audio_length)
    aligned_words_num = len(aligned_words_in_order) - 1

    result = []
    current_idx = 0
    for idx, sentence in enumerate(subtitles):
        words_num = max(1, len(re.findall(r'\b\w+\b', sentence.lower())))
        start_idx = min(aligned_words_num, current_idx)
        end_idx = min(aligned_words_num, current_idx + words_num - 1)
        start = _resolve_word_time(aligned_words_in_order, start_idx, ("start", "end"))
        end = _resolve_word_time(aligned_words_in_order, end_idx, ("end", "start"))
        if start is None and result:
            start = result[-1]["end"]
        if end is None:
            end = start

        current_idx += words_num
        duration = {"start": start, "end": end, "text": sentence}
        result.append(duration)

    if not result:
        return result

    result[0]["start"] = 0
    for idx, duration in enumerate(result):
        if duration["start"] is None:
            duration["start"] = result[idx - 1]["end"] if idx > 0 else 0
        if duration["end"] is None:
            if idx + 1 < len(result):
                duration["end"] = result[idx + 1]["start"]
            else:
                duration["end"] = audio_length
        if duration["end"] < duration["start"]:
            duration["end"] = duration["start"]
    result[-1]["end"] = audio_length
    return result


def _merge_timesteps(slide_sentence_timesteps):
    start_time_now = 0
    new_slide_sentence_timesteps = []
    for sentence_timesteps in slide_sentence_timesteps:
        duration = 0
        for idx in range(len(sentence_timesteps)):
            if sentence_timesteps[idx]["start"] is None:
                sentence_timesteps[idx]["start"] = sentence_timesteps[idx - 1]["end"] if idx > 0 else 0
            if sentence_timesteps[idx]["end"] is None:
                if idx + 1 < len(sentence_timesteps):
                    sentence_timesteps[idx]["end"] = sentence_timesteps[idx + 1]["start"]
                else:
                    sentence_timesteps[idx]["end"] = sentence_timesteps[idx]["start"]
            if sentence_timesteps[idx]["end"] < sentence_timesteps[idx]["start"]:
                sentence_timesteps[idx]["end"] = sentence_timesteps[idx]["start"]
        for idx in range(len(sentence_timesteps)):
            sentence_timesteps[idx]["start"] += start_time_now
            sentence_timesteps[idx]["end"] += start_time_now
            duration += sentence_timesteps[idx]["end"] - sentence_timesteps[idx]["start"]
        start_time_now += duration
        new_slide_sentence_timesteps.extend(sentence_timesteps)
    return new_slide_sentence_timesteps


def _whisper_worker_init(gpu_id, init_time_queue=None):
    global _whisper_model, _align_model, _align_metadata
    t0 = time.time()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    torch.cuda.set_device(0)
    _whisper_model = whisperx.load_model("large-v3", device="cuda")
    _align_model, _align_metadata = whisperx.load_align_model(language_code="en", device="cuda")
    if init_time_queue is not None:
        init_time_queue.put(time.time() - t0)


def _align_slide(args):
    slide_idx, slide_audio_path, subtitle, cursor = args
    audio = load_audio(slide_audio_path)
    result = _whisper_model.transcribe(slide_audio_path, language="en")
    aligned = align(
        transcript=result["segments"],
        align_model_metadata=_align_metadata,
        model=_align_model,
        audio=audio,
        device="cuda",
    )
    sentence_timesteps = timesteps(subtitle, aligned, slide_audio_path)
    for i in range(len(sentence_timesteps)):
        sentence_timesteps[i]["cursor"] = cursor[i]
    return slide_idx, sentence_timesteps


def _run_alignment_pool_for_gpu(gpu_id, tasks, processes_per_gpu=1):
    ctx = mp.get_context("spawn")
    worker_count = max(1, min(processes_per_gpu, len(tasks))) if tasks else 1
    init_time_queue = ctx.Queue()
    with ctx.Pool(
        processes=worker_count,
        initializer=_whisper_worker_init,
        initargs=(gpu_id, init_time_queue),
    ) as pool:
        results = pool.map(_align_slide, tasks)
    init_times = []
    while not init_time_queue.empty():
        init_times.append(init_time_queue.get_nowait())
    return results, max(init_times) if init_times else 0.0


def _generate_slide_sentence_timesteps(
    cursor_result,
    slide_audio_dir,
    gpu_list,
    processes_per_gpu=1,
    speech_verify_path=None,
):
    gpu_list = gpu_list or [0]
    slide_audio = os.listdir(slide_audio_dir)
    slide_audio = sorted(slide_audio, key=lambda x: int(re.search(r'\d+', x).group()))
    slide_audio = [path.join(slide_audio_dir, name) for name in slide_audio]
    speech_verify_manifest = load_speech_verification_manifest(speech_verify_path)
    speech_verify_by_slide = {
        int(slide.get("slide_index")): slide
        for slide in (speech_verify_manifest or {}).get("slides", [])
        if slide.get("slide_index") is not None
    }

    infos_by_slide = defaultdict(list)
    for info in cursor_result:
        infos_by_slide[info["slide"]].append(info)

    tasks_by_gpu = defaultdict(list)
    num_gpus = len(gpu_list)
    slide_sentence_timesteps = []
    for idx, slide_audio_path in enumerate(slide_audio):
        slide_infos = infos_by_slide.get(idx, [])
        subtitle = [clean_text(info["speech_text"]) for info in slide_infos]
        cursor = [info["cursor"] for info in slide_infos]
        slide_verify = speech_verify_by_slide.get(idx)
        timing_words = (slide_verify or {}).get("timing_words") or []
        audio_length = (slide_verify or {}).get("audio_duration_seconds") or get_audio_length(slide_audio_path)
        if slide_verify:
            sentence_timesteps = build_text_timing_segments(subtitle, timing_words, audio_length)
            for sentence_info, cursor_point in zip(sentence_timesteps, cursor):
                sentence_info["cursor"] = cursor_point
            slide_sentence_timesteps.append((idx, sentence_timesteps))
            continue
        gpu_id = gpu_list[idx % num_gpus]
        tasks_by_gpu[gpu_id].append((idx, slide_audio_path, subtitle, cursor))

    gpu_model_load_times = {}
    with ThreadPoolExecutor(max_workers=len(gpu_list)) as executor:
        future_to_gpu = {
            executor.submit(
                _run_alignment_pool_for_gpu,
                gpu_id,
                tasks,
                processes_per_gpu,
            ): gpu_id
            for gpu_id in gpu_list
            for tasks in [tasks_by_gpu.get(gpu_id, [])]
            if tasks
        }
        for future in as_completed(future_to_gpu):
            gpu_id = future_to_gpu[future]
            try:
                results, model_load_time = future.result()
                slide_sentence_timesteps.extend(results)
                gpu_model_load_times[gpu_id] = model_load_time
            except Exception as exc:
                raise RuntimeError(f"WhisperX worker on GPU {gpu_id} failed: {exc}") from exc

    slide_sentence_timesteps.sort(key=lambda item: item[0])
    model_load_time = max(gpu_model_load_times.values()) if gpu_model_load_times else 0.0
    return [sentence_timesteps for _, sentence_timesteps in slide_sentence_timesteps], model_load_time


def _load_slide_narrations(script_json_path, slide_script_path=None):
    if slide_script_path and os.path.exists(slide_script_path):
        with open(slide_script_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        slides = manifest.get("slides") or []
        return [str(slide.get("narration", "")).strip() for slide in slides]

    with open(script_json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    sections = data["sections"]
    return [str(section.get("narration", "")).strip() for section in sections]


def cursor_gen_per_sentence(
    script_path,
    slide_img_dir,
    slide_audio_dir,
    cursor_save_path,
    gpu_list,
    processes_per_gpu=1,
    alignment_processes_per_gpu=1,
    ui_tars_model_path=None,
    speech_verify_path=None,
):
    with open(script_path, 'r') as f: script_with_cursor = ''.join(f.readlines())
    parsed_speech = parse_script(script_with_cursor)
    cursor_token = ""

    slide_imgs = [name for name in os.listdir(slide_img_dir) if re.match(r'final_\d+\.png', name)]
    slide_imgs = sorted(slide_imgs, key=lambda x: int(re.search(r'\d+', x).group()))
    slide_imgs = [path.join(slide_img_dir, name) for name in slide_imgs]

    gpu_list = gpu_list or [0]
    num_gpus = len(gpu_list)
    process_idx = 0
    task_list = []
    for slide_idx in range(len(parsed_speech)):
        speech_with_cursor = parsed_speech[slide_idx]
        image_path = slide_imgs[slide_idx]
        for sentence_idx, (prompt, cursor_prompt) in enumerate(speech_with_cursor):
            gpu_id = gpu_list[process_idx % num_gpus]
            task_list.append((slide_idx, sentence_idx, prompt, cursor_prompt, image_path, gpu_id))
            process_idx += 1

    cursor_result, infer_model_load = _run_infer_pool(
        task_list,
        gpu_list,
        processes_per_gpu,
        ui_tars_model_path=ui_tars_model_path,
    )

    slide_w, slide_h = cv2.imread(slide_imgs[0]).shape[:2]
    for index in range(len(cursor_result)):
        if cursor_result[index]["cursor_prompt"] == "no":
            cursor_result[index]["cursor"] = (slide_w // 2, slide_h // 2)
        cursor_token += cursor_result[index]["token"]

    ## timesteps
    slide_sentence_timesteps, align_model_load = _generate_slide_sentence_timesteps(
        cursor_result,
        slide_audio_dir,
        gpu_list,
        alignment_processes_per_gpu,
        speech_verify_path=speech_verify_path,
    )

    new_slide_sentence_timesteps = _merge_timesteps(slide_sentence_timesteps)

    with open(cursor_save_path.replace(".json", "_mid.json"), 'w') as f: json.dump(cursor_result, f, indent=2)
    with open(cursor_save_path, 'w') as f: json.dump(new_slide_sentence_timesteps, f, indent=2)
    return len(cursor_token) / 4, infer_model_load + align_model_load


def cursor_gen_from_script_json(
    script_json_path,
    slide_img_dir,
    slide_audio_dir,
    cursor_save_path,
    gpu_list,
    processes_per_gpu=1,
    alignment_processes_per_gpu=1,
    ui_tars_model_path=None,
    speech_verify_path=None,
    slide_script_path=None,
):
    """Adapter for script.json format (from video_gen.py get_sentences).
    Splits each section's narration into sentences and assigns cursor prompts
    by cosine similarity to visual elements (image/table caption first, then text caption, then bullets).
    """
    slide_narrations = _load_slide_narrations(script_json_path, slide_script_path=slide_script_path)

    # Build parsed_speech: list of slides, each slide is list of (speech_text, cursor_prompt)
    parsed_speech = []
    for narration in slide_narrations:

        # Split narration into sentences
        sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', narration) if s.strip()]
        if not sentences:
            sentences = [narration]

        # Split each sentence into two halves (by comma/semicolon, or by word midpoint)
        def split_into_halves(sent):
            parts = re.split(r'[,;]\s*', sent)
            if len(parts) >= 2:
                mid = len(parts) // 2
                return [' '.join(parts[:mid]).strip(), ' '.join(parts[mid:]).strip()]
            words = sent.split()
            if len(words) <= 1:
                return [sent]
            mid = len(words) // 2
            return [' '.join(words[:mid]), ' '.join(words[mid:])]

        half_sentences = []
        for sent in sentences:
            half_sentences.extend(split_into_halves(sent))
        half_sentences = [s for s in half_sentences if s]

        # Use half-sentence text directly as cursor prompt
        slide_pairs = [(sent, sent) for sent in half_sentences]
        parsed_speech.append(slide_pairs)

    cursor_token = ""

    slide_imgs = [name for name in os.listdir(slide_img_dir) if re.match(r'final_\d+\.png', name)]
    slide_imgs = sorted(slide_imgs, key=lambda x: int(re.search(r'\d+', x).group()))
    slide_imgs = [path.join(slide_img_dir, name) for name in slide_imgs]

    gpu_list = gpu_list or [0]
    num_gpus = len(gpu_list)
    process_idx = 0
    task_list = []
    for slide_idx in range(len(parsed_speech)):
        speech_with_cursor = parsed_speech[slide_idx]
        image_path = slide_imgs[slide_idx]
        for sentence_idx, (prompt, cursor_prompt) in enumerate(speech_with_cursor):
            gpu_id = gpu_list[process_idx % num_gpus]
            task_list.append((slide_idx, sentence_idx, prompt, cursor_prompt, image_path, gpu_id))
            process_idx += 1

    cursor_result, infer_model_load = _run_infer_pool(
        task_list,
        gpu_list,
        processes_per_gpu,
        ui_tars_model_path=ui_tars_model_path,
    )

    slide_w, slide_h = cv2.imread(slide_imgs[0]).shape[:2]
    for index in range(len(cursor_result)):
        if cursor_result[index]["cursor_prompt"] == "no":
            cursor_result[index]["cursor"] = (slide_w // 2, slide_h // 2)
        cursor_token += cursor_result[index]["token"]

    ## timesteps
    slide_sentence_timesteps, align_model_load = _generate_slide_sentence_timesteps(
        cursor_result,
        slide_audio_dir,
        gpu_list,
        alignment_processes_per_gpu,
        speech_verify_path=speech_verify_path,
    )

    new_slide_sentence_timesteps = _merge_timesteps(slide_sentence_timesteps)

    with open(cursor_save_path.replace(".json", "_mid.json"), 'w') as f: json.dump(cursor_result, f, indent=2)
    with open(cursor_save_path, 'w') as f: json.dump(new_slide_sentence_timesteps, f, indent=2)
    return len(cursor_token) / 4, infer_model_load + align_model_load
