# Author: jingqiwu2020@163.com
import json
import re

import subprocess
import sys
import time

import argparse
import os
import tempfile
import warnings

import cv2
import torch

from openai import OpenAI

from src.save_code import save_dependencies_files
from src.script_gen_wjq import script_gen
from src.pdf2md import pdf_to_markdown

warnings.filterwarnings("ignore")

DEFAULT_HF_CACHE_HOME = os.path.expanduser("~/.cache/huggingface")
DEFAULT_UI_TARS_CACHE_DIR = os.path.join(
    os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")),
    "hub",
    "models--ByteDance-Seed--UI-TARS-1.5-7B",
)
DEFAULT_TTS_LEXICON_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "tts_pronunciation_lexicon.json")
DEFAULT_LOCAL_QWEN_BASE_URL = None
_F5_TTS_MODEL = None
_F5_TTS_VOCODER_DIR = None


def _timing_path(result_dir):
    return os.path.join(result_dir, "sat.json")


def _slide_backend_suffix(slide_backend):
    return "" if slide_backend == "genai" else f"_{slide_backend}"


def _slide_dir(result_dir, slide_backend):
    return os.path.join(result_dir, f"slides{_slide_backend_suffix(slide_backend)}")


def _slide_script_path(result_dir, slide_backend):
    return os.path.join(result_dir, _suffix_filename("slide_script.json", _slide_backend_suffix(slide_backend)))


def _ppt_path(result_dir, slide_backend):
    return os.path.join(result_dir, _suffix_filename("slides.pptx", _slide_backend_suffix(slide_backend)))


def _load_stage_timings(result_dir):
    timing_path = _timing_path(result_dir)
    if os.path.exists(timing_path):
        with open(timing_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            return data
    return {}


def _save_stage_timings(result_dir, timings):
    os.makedirs(result_dir, exist_ok=True)
    with open(_timing_path(result_dir), "w", encoding="utf-8") as f:
        json.dump(timings, f, indent=4, ensure_ascii=False)


def _record_stage_timing(result_dir, timings, key, seconds):
    timings[key] = round(float(seconds), 4)
    _save_stage_timings(result_dir, timings)


def _tts_artifact_suffix(model_type):
    return "" if model_type == "f5" else f"_{model_type}"


def _pipeline_artifact_suffix(model_type, slide_backend):
    return f"{_tts_artifact_suffix(model_type)}{_slide_backend_suffix(slide_backend)}"


def _suffix_filename(filename, suffix):
    if not suffix:
        return filename
    stem, ext = os.path.splitext(filename)
    return f"{stem}{suffix}{ext}"


def _stage_key(base_key, model_type, slide_backend="genai"):
    suffix = _pipeline_artifact_suffix(model_type, slide_backend)
    return base_key if not suffix else f"{base_key}{suffix}"


def _is_valid_video_file(video_path):
    if not video_path or not os.path.exists(video_path) or os.path.getsize(video_path) == 0:
        return False
    probe = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=codec_name",
            "-of", "default=noprint_wrappers=1:nokey=1",
            video_path,
        ],
        capture_output=True,
        text=True,
    )
    return probe.returncode == 0 and bool(probe.stdout.strip())


def _raise_if_merge_failed(result, output_path):
    if result.returncode != 0:
        raise RuntimeError(
            "Slide/audio merge command failed. "
            f"output={output_path} returncode={result.returncode}\n"
            f"stdout={(result.stdout or '').strip()}\n"
            f"stderr={(result.stderr or '').strip()}"
        )
    if not _is_valid_video_file(output_path):
        raise RuntimeError(f"Slide/audio merge produced an invalid video: {output_path}")


def _is_local_qwen_script_model(model_name):
    normalized = (model_name or "").strip().lower()
    return normalized in {"qwen", "qwen2.5", "qwen2_5", "local_qwen", "local_qwen2.5"}


def _resolve_script_model(model_name, local_qwen_model=None):
    normalized = (model_name or "").strip()
    if _is_local_qwen_script_model(normalized):
        return (
            (local_qwen_model or os.environ.get("LOCAL_QWEN_MODEL_NAME") or os.environ.get("QWEN_MODEL_NAME"))
            or "Qwen/Qwen2.5-7B-Instruct"
        ).strip()
    return normalized


def _build_script_client(args):
    base_url = args.script_openai_base_url or args.openai_base_url
    api_key = args.script_openai_api_key if args.script_openai_api_key is not None else args.openai_api_key
    return OpenAI(base_url=base_url, api_key=api_key or "EMPTY")


def configure_hf_cache_home():
    if any(os.environ.get(key) for key in ("HF_HOME", "HUGGINGFACE_HUB_CACHE", "HF_HUB_CACHE")):
        return
    if os.path.isdir(DEFAULT_HF_CACHE_HOME):
        os.environ["HF_HOME"] = DEFAULT_HF_CACHE_HOME


def resolve_hf_hub_cache_dir():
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


def _build_tts_artifacts(result_dir, model_type, talking_model, slide_backend="genai"):
    suffix = _pipeline_artifact_suffix(model_type, slide_backend)
    speech_dir_name = "speech" if not suffix else f"speech{suffix}"
    merge_dir_name = "merge" if not suffix else f"merge{suffix}"
    speech_verify_dir_name = "speech_verify" if not suffix else f"speech_verify{suffix}"
    talking_head_base = "talking_head" if talking_model == "hallo2" else f"talking_head_{talking_model}"
    talking_head_dir_name = talking_head_base if not suffix else f"{talking_head_base}{suffix}"
    pip_base = "5_pip.mp4" if talking_model == "hallo2" else f"5_pip_{talking_model}.mp4"
    return {
        "suffix": suffix,
        "speech_dir": os.path.join(result_dir, speech_dir_name),
        "speech_verify_dir": os.path.join(result_dir, speech_verify_dir_name),
        "speech_verify_path": os.path.join(result_dir, _suffix_filename("speech_verify.json", suffix)),
        "tts_manifest_path": os.path.join(result_dir, _suffix_filename("tts_plan.json", suffix)),
        "merge_tmp_dir": os.path.join(result_dir, merge_dir_name),
        "merge_stage1_path": os.path.join(result_dir, _suffix_filename("1_merge.mp4", suffix)),
        "merge_stage2_path": os.path.join(result_dir, _suffix_filename("2_merge.mp4", suffix)),
        "merge_stage3_path": os.path.join(result_dir, _suffix_filename("3_merge.mp4", suffix)),
        "cursor_path": os.path.join(result_dir, _suffix_filename("cursor.json", suffix)),
        "talking_head_dir": os.path.join(result_dir, talking_head_dir_name),
        "pip_output": os.path.join(result_dir, _suffix_filename(pip_base, suffix)),
    }


def _rewrite_missing_model_bin_error(exc, local_files_only):
    match = re.search(r"Unable to open file 'model\.bin' in model '([^']+)'", str(exc))
    if not match:
        return None

    model_dir = match.group(1)
    if local_files_only:
        return (
            "Local Faster-Whisper cache is incomplete: "
            f"`{model_dir}/model.bin` is missing. "
            "Provide `--ref_text`, enable `--tts_allow_asr_downloads`, "
            "or repair/remove the broken snapshot and rerun."
        )
    return (
        "Faster-Whisper resolved an incomplete cached snapshot: "
        f"`{model_dir}/model.bin` is missing. "
        "Repair/remove the broken Hugging Face cache entry and rerun."
    )


def transcribe_with_whisperx(
    audio_path,
    lang="en",
    device="cuda" if torch.cuda.is_available() else "cpu",
    local_files_only=False,
    model_name="large-v2",
):
    import whisperx

    print(f"Using device: {device}")
    configure_hf_cache_home()
    hf_cache_dir = resolve_hf_hub_cache_dir()
    print(
        "WhisperX config:",
        {
            "audio_path": audio_path,
            "lang": lang,
            "model_name": model_name,
            "local_files_only": local_files_only,
            "HF_HOME": os.environ.get("HF_HOME"),
            "HF_HUB_CACHE": os.environ.get("HF_HUB_CACHE"),
            "resolved_hf_cache_dir": hf_cache_dir,
        },
    )
    import soundfile as sf
    audio_duration = sf.info(audio_path).duration

    t0 = time.time()
    # Disable VAD for short ref audio to avoid truncation
    try:
        model = whisperx.load_model(
            model_name,
            device=device,
            compute_type="float16" if device == "cuda" else "int8",
            language=lang,
            vad_options={"vad_onset": 0.05, "vad_offset": 0.01},
            download_root=hf_cache_dir,
            local_files_only=local_files_only,
        )
    except RuntimeError as exc:
        rewritten = _rewrite_missing_model_bin_error(exc, local_files_only=local_files_only)
        if rewritten:
            raise RuntimeError(rewritten) from exc
        raise
    result = model.transcribe(audio_path, language=lang)
    model_load_time = time.time() - t0
    segment_text = " ".join(seg.get("text", "").strip() for seg in result.get("segments", [])).strip()

    try:
        model_a, metadata = whisperx.load_align_model(
            language_code=result["language"],
            device=device,
            model_dir=hf_cache_dir,
        )
        result_aligned = whisperx.align(result["segments"], model_a, metadata, audio_path, device)
    except Exception as exc:
        print(f"WhisperX alignment unavailable, falling back to segment text only: {exc}")
        print(f"Transcribed (duration={audio_duration:.2f}s): {repr(segment_text)}")
        return segment_text, model_load_time

    # Collect all words, then trim trailing low-score words (hallucinated tail)
    words = []
    for seg in result_aligned["segments"]:
        for w in seg.get("words", []):
            words.append((w["word"].strip(), w.get("score", 1.0)))
    while words and words[-1][1] is not None and words[-1][1] < 0.1:
        words.pop()
    text = " ".join(w for w, s in words)
    print(f"Transcribed (duration={audio_duration:.2f}s): {repr(text)}")
    return text, model_load_time


def build_fallback_ref_text(sentences, max_chars=120):
    for sentence in sentences:
        normalized = " ".join(str(sentence).replace("\n", " ").split()).strip()
        if len(normalized) >= 12:
            return normalized[:max_chars]
    return "This reference audio contains academic presentation speech."


def resolve_f5_ref_text(ref_audio, ref_text, ref_lang="en", allow_asr_downloads=False, fallback_sentences=None):
    if ref_text is not None:
        return ref_text, 0.0

    print(
        "F5 ref_text missing; transcribing ref_audio with settings:",
        {
            "ref_audio": ref_audio,
            "ref_lang": ref_lang,
            "allow_asr_downloads": allow_asr_downloads,
            "HF_HOME": os.environ.get("HF_HOME"),
        },
    )
    try:
        resolved_ref_text, load_t = transcribe_with_whisperx(
            ref_audio,
            lang=ref_lang,
            local_files_only=not allow_asr_downloads,
        )
        if not str(resolved_ref_text).strip():
            raise RuntimeError("WhisperX returned empty reference transcription.")
        return resolved_ref_text, load_t
    except Exception as exc:
        if fallback_sentences:
            fallback_ref_text = build_fallback_ref_text(fallback_sentences)
            print(
                "WhisperX reference transcription unavailable; "
                f"using script-derived fallback ref_text instead: {exc}"
            )
            return fallback_ref_text, 0.0
        raise RuntimeError(
            "WhisperX reference transcription unavailable for F5-TTS. "
            "Provide --ref_text explicitly or fix the ref_audio/WhisperX setup. "
            f"Original error: {exc}"
        ) from exc


def _seed_for_slide(tts_seed, slide_idx, attempt=0):
    if tts_seed is None:
        return None
    return int(tts_seed) + slide_idx * 997 + attempt


def _resolve_flattened_hf_symlink(path):
    """Resolve Hugging Face cache symlinks flattened into small text files."""
    if os.path.islink(path) or not os.path.isfile(path) or os.path.getsize(path) > 512:
        return path

    try:
        with open(path, "r", encoding="utf-8") as f:
            pointer = f.read().strip()
    except (OSError, UnicodeDecodeError):
        return path

    if not pointer or os.path.isabs(pointer) or "\n" in pointer:
        return path
    resolved = os.path.realpath(os.path.join(os.path.dirname(path), pointer))
    return resolved if os.path.isfile(resolved) else path


def _get_f5_tts_model():
    global _F5_TTS_MODEL, _F5_TTS_VOCODER_DIR
    if _F5_TTS_MODEL is not None:
        return _F5_TTS_MODEL, 0.0

    t0 = time.time()
    from f5_tts.api import F5TTS
    from huggingface_hub import hf_hub_download

    hf_cache_dir = os.environ.get("HF_HOME")
    vocoder_files = {
        filename: _resolve_flattened_hf_symlink(
            hf_hub_download(
                repo_id="charactr/vocos-mel-24khz",
                filename=filename,
                cache_dir=hf_cache_dir,
            )
        )
        for filename in ("config.yaml", "pytorch_model.bin")
    }
    try:
        import yaml

        with open(vocoder_files["config.yaml"], "r", encoding="utf-8") as f:
            vocoder_config = yaml.safe_load(f)
    except (OSError, yaml.YAMLError) as exc:
        raise RuntimeError("Vocos config cache file is invalid.") from exc
    required_sections = {"feature_extractor", "backbone", "head"}
    if not isinstance(vocoder_config, dict) or not required_sections <= vocoder_config.keys():
        raise RuntimeError(
            "Vocos config cache file is invalid. Remove the cached "
            "charactr/vocos-mel-24khz snapshot and download it again."
        )
    if os.path.getsize(vocoder_files["pytorch_model.bin"]) < 1_000_000:
        raise RuntimeError("Vocos model cache file is invalid.")

    _F5_TTS_VOCODER_DIR = tempfile.TemporaryDirectory(prefix="paper2video-vocos-")
    for filename, source_path in vocoder_files.items():
        os.symlink(source_path, os.path.join(_F5_TTS_VOCODER_DIR.name, filename))

    checkpoint_path = _resolve_flattened_hf_symlink(
        hf_hub_download(
            repo_id="SWivid/F5-TTS",
            filename="F5TTS_v1_Base/model_1250000.safetensors",
            cache_dir=hf_cache_dir,
        )
    )
    if os.path.getsize(checkpoint_path) < 1_000_000:
        raise RuntimeError(
            "F5-TTS checkpoint cache file is invalid. Remove the cached "
            "SWivid/F5-TTS snapshot and download it again."
        )

    _F5_TTS_MODEL = F5TTS(
        vocoder_local_path=_F5_TTS_VOCODER_DIR.name,
        ckpt_file=checkpoint_path,
        hf_cache_dir=hf_cache_dir,
    )
    return _F5_TTS_MODEL, time.time() - t0


def inference_f5(text_prompt, save_path, ref_audio, ref_text, seed=None, speed=None, f5tts=None):
    if f5tts is None:
        f5tts, model_load_time = _get_f5_tts_model()
    else:
        model_load_time = 0.0
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    # 2. 强制生成空文件（如果不存在则创建，存在则清空）
    with open(save_path, 'wb') as f:
        pass   # 仅创建/清空文件
    infer_kwargs = dict(
        ref_file=ref_audio,
        ref_text=ref_text,
        gen_text=text_prompt,
        file_wave=save_path,
        seed=seed,
    )
    if speed is not None:
        infer_kwargs["speed"] = speed
    wav, sr, spec = f5tts.infer(**infer_kwargs)
    return model_load_time


def get_sentences(script_json_path, slide_script_path=None):
    if slide_script_path and os.path.exists(slide_script_path):
        with open(slide_script_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        slides = manifest.get("slides") or []
        return [str(slide.get("narration", "")).strip() for slide in slides]

    sentences = []
    with open(script_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    for i in range(len(data["sections"])):
        section = data["sections"][i]
        sentences.append(section['narration'])
    return sentences


def _build_tts_script_path(script_json_path, speech_save_dir, slide_script_path=None):
    if not (slide_script_path and os.path.exists(slide_script_path)):
        return script_json_path

    slide_sentences = get_sentences(script_json_path, slide_script_path=slide_script_path)
    speech_dir_name = os.path.basename(os.path.normpath(speech_save_dir))
    speech_suffix = speech_dir_name[len("speech"):] if speech_dir_name.startswith("speech") else ""
    tts_script_path = os.path.join(
        os.path.dirname(speech_save_dir),
        _suffix_filename("tts_slide_script.json", speech_suffix),
    )
    payload = {
        "title": "",
        "authors": [],
        "institutions": [],
        "sections": [
            {
                "chapter": "",
                "narration": sentence,
                "visual_text": {"caption": "", "bullets": []},
                "visual_elements": {},
            }
            for sentence in slide_sentences
        ],
    }
    with open(tts_script_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return tts_script_path


def tts_per_slide(model_type, script_path, speech_save_dir, ref_audio, ref_text=None,
                  ref_lang="en", lexicon_path=DEFAULT_TTS_LEXICON_PATH,
                  disable_auto_lexicon=False, fish_api_key=None, manifest_path=None,
                  tts_seed=42, allow_asr_downloads=False, slide_script_path=None):
    if model_type == "f5":
        sentences = get_sentences(script_path, slide_script_path=slide_script_path)
        os.makedirs(speech_save_dir, exist_ok=True)
        total_model_load = 0.0
        f5tts = None
        if ref_text is None:
            ref_text, load_t = resolve_f5_ref_text(
                ref_audio,
                ref_text,
                ref_lang=ref_lang,
                allow_asr_downloads=allow_asr_downloads,
                fallback_sentences=sentences,
            )
            total_model_load += load_t
        f5tts, load_t = _get_f5_tts_model()
        total_model_load += load_t
        for slide_idx, subtitle in enumerate(sentences):
            speech_result_path = os.path.join(speech_save_dir, f"{slide_idx}.wav")
            total_model_load += inference_f5(
                subtitle,
                speech_result_path,
                ref_audio,
                ref_text,
                seed=_seed_for_slide(tts_seed, slide_idx),
                f5tts=f5tts,
            )
        return total_model_load

    if model_type in {"innovative", "s2pro"}:
        os.makedirs(speech_save_dir, exist_ok=True)
        resolved_script_path = _build_tts_script_path(
            script_path,
            speech_save_dir,
            slide_script_path=slide_script_path,
        )
        cmd = [
            sys.executable,
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "innovative_tts_gen.py"),
            "--script_path", resolved_script_path,
            "--speech_save_dir", speech_save_dir,
            "--ref_audio", ref_audio,
            "--ref_lang", ref_lang,
            "--manifest_path", manifest_path or os.path.join(os.path.dirname(speech_save_dir), "tts_plan.json"),
            "--backend", "s2pro" if model_type == "s2pro" else "auto",
        ]
        if model_type == "innovative":
            cmd.append("--prioritize_similarity")
        if allow_asr_downloads:
            cmd.append("--allow_asr_downloads")
        if ref_text:
            cmd.extend(["--ref_text", ref_text])
        if lexicon_path:
            cmd.extend(["--lexicon_path", lexicon_path])
        if disable_auto_lexicon:
            cmd.append("--disable_auto_lexicon")
        if tts_seed is not None and model_type != "innovative":
            cmd.extend(["--seed", str(tts_seed)])
        resolved_fish_api_key = fish_api_key or os.environ.get("FISH_API_KEY")
        if resolved_fish_api_key:
            cmd.extend(["--fish_api_key", resolved_fish_api_key, "--enable_s2pro"])
        elif model_type == "s2pro":
            cmd.append("--enable_s2pro")
        print(cmd)
        subprocess.run(cmd, check=True, text=True)
        return 0.0

    raise ValueError(f"Unsupported TTS model_type: {model_type}")


def merge_video(result_dir, slide_image_dir, speech_save_dir, script_path=None, max_words=8,
                merge_tmp_dir=None, merged_video_path=None, subtitled_video_path=None,
                speech_verify_path=None, speech_verify_dir=None, slide_script_path=None):
    from src.subtitle_render import add_subtitles

    tmp_merge_dir = merge_tmp_dir or os.path.join(result_dir, "merge")
    os.makedirs(tmp_merge_dir, exist_ok=True)
    list_txt = os.path.join(tmp_merge_dir, "list.txt")
    if os.path.exists(list_txt):
        os.remove(list_txt)
    open(list_txt, "w").close()
    tmp_merge_1 = merged_video_path or os.path.join(result_dir, "1_merge.mp4")
    if os.path.exists(tmp_merge_1):
        os.remove(tmp_merge_1)
    image_size = cv2.imread(os.path.join(slide_image_dir, 'final_0.png')).shape
    size = max(image_size[0] // 6, image_size[1] // 6)
    num_slide = len([f for f in os.listdir(slide_image_dir) if f.startswith('final_') and f.endswith('.png')])
    merge_cmd = ["bash", "./src/1_merge_light.bash", slide_image_dir, speech_save_dir, tmp_merge_dir,
                 str(num_slide), tmp_merge_1]

    print(merge_cmd)
    merge_result = subprocess.run(merge_cmd, text=True, capture_output=True)
    _raise_if_merge_failed(merge_result, tmp_merge_1)

    # Reuse stage-2 speech verification if available; otherwise build it here.
    from src.subtitle_render import (
        build_fallback_subtitle_segments,
        build_speech_verification,
        load_speech_verification_manifest,
        load_whisperx_resources,
        save_speech_verification_manifest,
    )
    import soundfile as sf

    script_sentences = []
    if script_path and os.path.exists(script_path):
        script_sentences = get_sentences(script_path, slide_script_path=slide_script_path)

    existing_manifest = load_speech_verification_manifest(speech_verify_path)
    existing_slides = (existing_manifest or {}).get("slides", [])
    existing_by_index = {
        int(slide.get("slide_index")): slide
        for slide in existing_slides
        if slide.get("slide_index") is not None
    }
    if (
        len(existing_by_index) == num_slide
        and all(idx in existing_by_index for idx in range(num_slide))
        and all(existing_by_index[idx].get("subtitle_segments") for idx in range(num_slide))
    ):
        print(f"[Subtitle] Reusing existing speech verification from {speech_verify_path}")
        all_segments = []
        time_offset = 0.0
        for i in range(num_slide):
            slide_verify = existing_by_index[i]
            for seg in slide_verify.get("subtitle_segments", []):
                all_segments.append({
                    "text": seg["text"],
                    "start": seg["start"] + time_offset,
                    "end": seg["end"] + time_offset,
                })
            time_offset += float(slide_verify.get("audio_duration_seconds", 0.0))

        front_size = size / 10
        tmp_merge_3 = subtitled_video_path or os.path.join(result_dir, "2_merge.mp4")
        add_subtitles(tmp_merge_1, tmp_merge_3, front_size, segments=all_segments if all_segments else None)
        return 0.0

    subtitle_device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Subtitle] Loading WhisperX once on {subtitle_device}...")
    try:
        t0 = time.time()
        whisper_resources = load_whisperx_resources(device=subtitle_device)
        model_load_time = time.time() - t0
    except Exception as exc:
        print(f"[Subtitle] WhisperX unavailable, continuing without subtitle timing: {exc}")
        whisper_resources = None
        model_load_time = 0.0

    all_segments = []
    speech_verify_slides = []
    time_offset = 0.0

    for i in range(num_slide):
        wav_path = os.path.join(speech_save_dir, f"{i}.wav")
        if not os.path.exists(wav_path):
            continue
        duration = sf.info(wav_path).duration

        script_text = script_sentences[i] if i < len(script_sentences) else None

        print(f"[Subtitle] Aligning slide {i} audio with WhisperX...")
        try:
            if whisper_resources is None:
                raise RuntimeError("WhisperX resources unavailable")
            slide_verify = build_speech_verification(
                wav_path,
                slide_index=i,
                script_text=script_text,
                lang="en",
                max_words=max_words,
                whisper_resources=whisper_resources,
            )
            segs = slide_verify["subtitle_segments"]
        except Exception as e:
            print(f"[Subtitle] WhisperX alignment failed for slide {i}: {e}; using even script timing.")
            segs = build_fallback_subtitle_segments(script_text, duration, max_words=max_words)
            slide_verify = {
                "slide_index": i,
                "audio_path": os.path.abspath(wav_path),
                "audio_duration_seconds": round(float(duration), 4),
                "script_text": script_text or "",
                "asr_text": "",
                "timing_source": "script_even",
                "timing_words": [],
                "subtitle_segments": segs,
                "verify": {
                    "status": "timing_fallback",
                    "error": str(e),
                },
            }
        speech_verify_slides.append(slide_verify)

        for seg in segs:
            all_segments.append({
                "text": seg["text"],
                "start": seg["start"] + time_offset,
                "end": seg["end"] + time_offset,
            })
        time_offset += duration

    save_speech_verification_manifest(
        speech_verify_path or os.path.join(result_dir, "speech_verify.json"),
        speech_verify_slides,
        per_slide_dir=speech_verify_dir,
    )

    # render subtitle
    front_size = size / 10
    tmp_merge_3 = subtitled_video_path or os.path.join(result_dir, "2_merge.mp4")
    add_subtitles(tmp_merge_1, tmp_merge_3, front_size, segments=all_segments if all_segments else None)
    return model_load_time


# ===== argument parser =====
def parse_args():
    parser = argparse.ArgumentParser(description="Paper2Video Pipeline")

    parser.add_argument(
        "--image_generate_model",
        type=str,
        nargs="+",
        default=["gemini-3.1-flash-image-preview-official"],#"gemini-3-pro-image-preview",
        help="Model(s) used for image generation. If multiple are given, fallback to next on failure.",
    )
    parser.add_argument(
        "--style_model",
        type=str,
        default="gpt-4.1",
        help="Model used for style generation",
    )
    parser.add_argument(
        "--judge_model",
        type=str,
        default="gpt-4.1",
        help="Model used for judging / evaluation",
    )
    parser.add_argument(
        "--script_model",
        type=str,
        default="gpt-4.1",
        help="Model used for script generation. For local Qwen2.5, pass qwen/qwen2.5 and configure the local endpoint args below.",
    )
    parser.add_argument(
        "--script_openai_base_url",
        type=str,
        default=os.environ.get("SCRIPT_OPENAI_BASE_URL"),
        help="Optional script-generation-only OpenAI-compatible API base URL. Falls back to --openai_base_url.",
    )
    parser.add_argument(
        "--script_openai_api_key",
        type=str,
        default=os.environ.get("SCRIPT_OPENAI_API_KEY"),
        help="Optional script-generation-only OpenAI-compatible API key. Falls back to --openai_api_key.",
    )
    parser.add_argument(
        "--local_qwen_base_url",
        type=str,
        default=os.environ.get("LOCAL_QWEN_BASE_URL"),
        help="Optional local OpenAI-compatible endpoint used when --script_model is qwen/qwen2.5. Set LOCAL_QWEN_BASE_URL when using a local server.",
    )
    parser.add_argument(
        "--local_qwen_api_key",
        type=str,
        default=os.environ.get("LOCAL_QWEN_API_KEY"),
        help="Optional API key for the local Qwen endpoint. Defaults to the script/global OpenAI key, or EMPTY when omitted.",
    )
    parser.add_argument(
        "--local_qwen_model",
        type=str,
        default=os.environ.get("LOCAL_QWEN_MODEL_NAME", os.environ.get("QWEN_MODEL_NAME", "Qwen/Qwen2.5-7B-Instruct")),
        help="Served model name used when --script_model is qwen/qwen2.5.",
    )
    parser.add_argument("--speech_length", type=int, default=1)
    parser.add_argument(
        "--slide_backend",
        type=str,
        default="genai",
        choices=["genai", "ppt"],
        help="Stage-1 slide backend: direct GenAI image generation or python-pptx rendering.",
    )
    parser.add_argument(
        "--slide_action",
        type=str,
        default="auto",
        choices=["auto", "refine", "regenerate"],
        help=(
            "Action used for GenAI slide retries. 'auto' uses the learned decision policy; "
            "the other choices force an ablation action after the seed attempt."
        ),
    )
    parser.add_argument(
        "--ppt_export_dpi",
        type=int,
        default=200,
        help="DPI used when exporting PPT slides to PNG images for downstream video stages.",
    )
    parser.add_argument(
        "--result_dir",
        type=str,
        default="tmp/paper2video_gemini-3-pro_gpt_style_1min",
        help="Base directory for all outputs",
    )
    parser.add_argument("--paper-latex-root", type=str, default=None)
    parser.add_argument("--paper-pdf", type=str, default=None,
                        help="Path to a PDF file. Mutually exclusive with --paper-latex-root.")
    parser.add_argument("--speaker", type=str, default=None)
    parser.add_argument("--ref_img", type=str, default=None,
                        help="Reference image for speaker head generation")
    parser.add_argument("--gpu_list", type=lambda s: [int(x) for x in s.split(',')], default=[0],
                        help="GPU list for talking head generation (e.g. 0,1)")
    parser.add_argument(
        "--cursor_processes_per_gpu",
        type=int,
        default=int(os.environ.get("CURSOR_PROCESSES_PER_GPU", 1)),
        help="Number of UI-TARS worker processes per GPU for stage 4 cursor inference.",
    )
    parser.add_argument(
        "--cursor_alignment_processes_per_gpu",
        type=int,
        default=int(os.environ.get("CURSOR_ALIGNMENT_PROCESSES_PER_GPU", 1)),
        help="Number of WhisperX alignment worker processes per GPU for stage 4 timing alignment.",
    )
    parser.add_argument(
        "--talking_processes_per_gpu",
        type=int,
        default=int(os.environ.get("TALKING_PROCESSES_PER_GPU", 1)),
        help="Number of concurrent talking-head jobs per GPU for stage 5. Increase carefully to avoid OOM.",
    )

    parser.add_argument(
        "--model_type",
        type=str,
        default="f5",
        choices=["f5", "innovative", "s2pro", "f6", "other"],
        help="TTS model type selector",
    )

    parser.add_argument(
        "--talking_model",
        type=str,
        default="ditto",
        choices=["hallo2", "ditto", "liveportrait"],
        help="Talking head model used in stage 5.",
    )

    parser.add_argument(
        "--liveportrait_root",
        type=str,
        default=os.environ.get("LIVEPORTRAIT_ROOT"),
        help="Optional local LivePortrait repo path. If omitted, stage 5 will auto-detect ./LivePortrait or ./liveportrait.",
    )

    parser.add_argument(
        "--liveportrait_python",
        type=str,
        default=os.environ.get("LIVEPORTRAIT_PYTHON"),
        help="Optional Python executable used to run LivePortrait. Defaults to the current interpreter.",
    )

    parser.add_argument(
        "--liveportrait_script",
        type=str,
        default=os.environ.get("LIVEPORTRAIT_SCRIPT"),
        help="Optional LivePortrait inference entry script. Defaults to inference.py under liveportrait_root.",
    )

    parser.add_argument(
        "--ditto_root",
        type=str,
        default=os.environ.get("DITTO_ROOT"),
        help="Optional local Ditto repo path. If omitted, stage 5 will auto-detect ./ditto-talkinghead, ./Ditto, or ./ditto.",
    )

    parser.add_argument(
        "--ditto_python",
        type=str,
        default=os.environ.get("DITTO_PYTHON"),
        help="Optional Python executable used to run Ditto. Defaults to the current interpreter.",
    )

    parser.add_argument(
        "--ditto_script",
        type=str,
        default=os.environ.get("DITTO_SCRIPT"),
        help="Optional Ditto inference entry script. Defaults to inference.py under ditto_root.",
    )

    parser.add_argument(
        "--ditto_data_root",
        type=str,
        default=os.environ.get("DITTO_DATA_ROOT"),
        help="Optional Ditto model directory. Defaults to auto-detected checkpoints under ditto_root.",
    )

    parser.add_argument(
        "--ditto_cfg_pkl",
        type=str,
        default=os.environ.get("DITTO_CFG_PKL"),
        help="Optional Ditto config pickle. Defaults to auto-detected trt/pytorch config under ditto_root/checkpoints/ditto_cfg.",
    )

    parser.add_argument(
        "--ref_audio",
        type=str,
        default=None,
        help="Reference audio path",
    )

    parser.add_argument(
        "--ref_text",
        type=str,
        default=None,
        help="Optional reference text",
    )
    parser.add_argument(
        "--tts_ref_lang",
        type=str,
        default="en",
        help="Reference audio language used by TTS transcription/alignment helpers.",
    )
    parser.add_argument(
        "--tts_lexicon_path",
        type=str,
        default=DEFAULT_TTS_LEXICON_PATH,
        help="Pronunciation lexicon JSON used by innovative/S2-Pro TTS.",
    )
    parser.add_argument(
        "--tts_disable_auto_lexicon",
        action="store_true",
        default=False,
        help="Disable automatic technical text normalization in innovative/S2-Pro TTS.",
    )
    parser.add_argument(
        "--fish_api_key",
        type=str,
        default=os.environ.get("FISH_API_KEY"),
        help="Optional Fish Audio API key used when innovative/S2-Pro TTS enables Fish backend.",
    )
    parser.add_argument(
        "--tts_seed",
        type=int,
        default=42,
        help="Fixed RNG seed for F5-TTS in innovative mode to ensure consistent voice across chunks.",
    )
    parser.add_argument(
        "--tts_allow_asr_downloads",
        action="store_true",
        default=False,
        help="Allow TTS reference-audio transcription to download WhisperX ASR models when ref_text is missing.",
    )
    parser.add_argument("--script_prompt_path",type=str,default='src/prompts/script_new2.txt')
    parser.add_argument("--use_style", action="store_true", default=True,
                        help="Enable style consistency control (default: True). Use --no_style to disable.")
    parser.add_argument("--no_style", action="store_true", default=False,
                        help="Disable style consistency control.")
    parser.add_argument(
        "--ui_tars_model_path",
        type=str,
        default=os.environ.get("UI_TARS_MODEL_PATH", DEFAULT_UI_TARS_CACHE_DIR),
        help="Local UI-TARS model/cache path used by stage 4. Supports a snapshot dir or a Hugging Face cache dir.",
    )

    parser.add_argument(
        "--stages",
        type=int,
        nargs="+",
        default=[0],
        help="Pipeline stages to run (e.g., --stages 1 2 3)",
    )

    parser.add_argument(
        "--openai_base_url",
        type=str,
        default=os.environ.get("OPENAI_BASE_URL"),
        help="OpenAI-compatible API base URL",
    )

    parser.add_argument(
        "--openai_api_key",
        type=str,
        default=os.environ.get("OPENAI_API_KEY", ""),
        help="OpenAI-compatible API key",
    )
#     parser.add_argument(
#     "--override",
#     action="store_true",
#     help="Override existing files/settings"
# )
    return parser.parse_args()


# ===== main =====
if __name__ == '__main__':

    args = parse_args()
    logged_args = vars(args).copy()
    for key in logged_args:
        if any(secret_name in key.lower() for secret_name in ("api_key", "token", "password", "secret", "base_url")):
            logged_args[key] = "***" if logged_args[key] else logged_args[key]
    print(argparse.Namespace(**logged_args))
    stage_timings = _load_stage_timings(args.result_dir)
    pipeline_start_time = time.time()

    # Validate input source
    if args.paper_pdf is None and args.paper_latex_root is None:
        raise ValueError("Provide --paper-pdf or --paper-latex-root.")

    if args.paper_pdf and args.paper_latex_root:
        print("Error: --paper-pdf and --paper-latex-root are mutually exclusive.")
        sys.exit(1)

    # Determine paper root and type
    if args.paper_pdf:
        paper_type = "pdf"
        pdf_content_dir = os.path.join(args.result_dir, "pdf_content")
        os.makedirs(pdf_content_dir, exist_ok=True)
        md_path = os.path.join(pdf_content_dir, "paper.md")
        if not os.path.exists(md_path):
            print(f"========== Converting PDF to Markdown ==========")
            pdf_start_time = time.time()
            md_content = pdf_to_markdown(args.paper_pdf, pdf_content_dir)
            with open(md_path, 'w', encoding='utf-8') as f:
                f.write(md_content)
            pdf_duration = time.time() - pdf_start_time
            _record_stage_timing(args.result_dir, stage_timings, "pdf_to_markdown", pdf_duration)
            print(f"PDF converted: {pdf_content_dir}")
        paper_root = pdf_content_dir
    else:
        paper_type = "latex"
        paper_root = args.paper_latex_root

    # auto-generate dependent paths if not provided
    script_path = os.path.join(args.result_dir, "script.json")
    slide_image_dir = _slide_dir(args.result_dir, args.slide_backend)
    ppt_save_path = _ppt_path(args.result_dir, args.slide_backend)
    slide_script_path = _slide_script_path(args.result_dir, args.slide_backend)
    active_slide_script_path = slide_script_path if args.slide_backend == "ppt" else None

    tts_artifacts = _build_tts_artifacts(
        args.result_dir,
        args.model_type,
        args.talking_model,
        slide_backend=args.slide_backend,
    )
    speech_save_dir = tts_artifacts["speech_dir"]
    speech_verify_dir = tts_artifacts["speech_verify_dir"]
    speech_verify_path = tts_artifacts["speech_verify_path"]
    tts_manifest_path = tts_artifacts["tts_manifest_path"]
    merge_tmp_dir = tts_artifacts["merge_tmp_dir"]
    merge_stage1_path = tts_artifacts["merge_stage1_path"]
    merge_stage2_path = tts_artifacts["merge_stage2_path"]
    merge_stage3_path = tts_artifacts["merge_stage3_path"]
    cursor_save_path = tts_artifacts["cursor_path"]
    talking_head_dir = tts_artifacts["talking_head_dir"]
    pip_output = tts_artifacts["pip_output"]

    client = OpenAI(
        base_url=args.openai_base_url,
        api_key=args.openai_api_key or "EMPTY",
    )
    script_client = _build_script_client(args)
    resolved_script_model = _resolve_script_model(args.script_model, args.local_qwen_model)
    if resolved_script_model != args.script_model:
        print(f"Resolved script model alias: {args.script_model} -> {resolved_script_model}")
    if str(script_client.base_url) != str(client.base_url):
        print("Using a dedicated script endpoint from configuration.")
    save_dependencies_files(os.path.join(args.result_dir, os.path.join(sys.argv[0])), args)

    def _script_json_is_valid(path):
        if not os.path.exists(path):
            return False
        try:
            with open(path, "r", encoding="utf-8") as _f:
                _data = json.load(_f)
        except Exception:
            return False
        return isinstance(_data, dict)

    if 0 in args.stages and not _script_json_is_valid(script_path):
        if os.path.exists(script_path):
            print(f"Existing {script_path} is not a valid dict-format script; regenerating.")

        print("========== Generate script ==========")
        start_time = time.time()

        content = script_gen(script_client, model=resolved_script_model, prompt_path=args.script_prompt_path,
                             tex_dir=paper_root, script_path=script_path, speech_length=args.speech_length,
                             paper_type=paper_type)
        duration = time.time() - start_time
        _record_stage_timing(args.result_dir, stage_timings, "script_gen", duration)
        print("Generate script took", duration, "seconds")


    if 1 in args.stages:
        if args.slide_backend == "ppt":
            from src.draw_ppt import generate_ppt_assets as generate_ppt_via_ppt
        else:
            from slide_gen_genai import generate_ppt as generate_ppt_genai

        print("========== Generate slides ==========")
        start_time = time.time()
        os.makedirs(slide_image_dir, exist_ok=True)

        if args.slide_backend == "ppt":
            generate_ppt_via_ppt(
                script_path,
                ppt_save_path,
                slide_image_dir,
                root=paper_root,
                slide_script_path=slide_script_path,
                export_dpi=args.ppt_export_dpi,
            )
        else:
            generate_ppt_genai(
                image_generate_model=args.image_generate_model,
                judge_model=args.judge_model,
                style_model=args.style_model,
                script_path=script_path,
                client=client,
                save_dir=slide_image_dir,
                root=paper_root,
                use_style=not args.no_style,
                slide_action=args.slide_action,
            )
        end_time = time.time()
        duration = end_time - start_time
        _record_stage_timing(
            args.result_dir,
            stage_timings,
            _stage_key("slide_gen", args.model_type, args.slide_backend),
            duration,
        )
        print("Generate slides took", duration, "seconds")

    if 2 in args.stages:
        print("========== Generate speech ==========")
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start_time = time.time()
        resolved_ref_text = args.ref_text
        ref_text_model_load = 0.0
        if args.model_type == "f5":
            ref_fallback_sentences = get_sentences(
                script_path,
                slide_script_path=active_slide_script_path,
            )
            resolved_ref_text, ref_text_model_load = resolve_f5_ref_text(
                args.ref_audio,
                args.ref_text,
                ref_lang=args.tts_ref_lang,
                allow_asr_downloads=getattr(args, "tts_allow_asr_downloads", False),
                fallback_sentences=ref_fallback_sentences,
            )
        tts_model_load = tts_per_slide(
            args.model_type,
            script_path,
            speech_save_dir,
            args.ref_audio,
            resolved_ref_text,
            ref_lang=args.tts_ref_lang,
            lexicon_path=args.tts_lexicon_path,
            disable_auto_lexicon=args.tts_disable_auto_lexicon,
            fish_api_key=args.fish_api_key,
            manifest_path=tts_manifest_path,
            tts_seed=getattr(args, "tts_seed", 42),
            allow_asr_downloads=getattr(args, "tts_allow_asr_downloads", False),
            slide_script_path=active_slide_script_path,
        )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        duration = time.time() - start_time - ((tts_model_load or 0.0) + ref_text_model_load)
        _record_stage_timing(
            args.result_dir,
            stage_timings,
            _stage_key("tts", args.model_type, args.slide_backend),
            duration,
        )
        print("Generate speech took", duration, "seconds")

    if 3 in args.stages:
        print("========== Merge video ==========")
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start_time = time.time()
        merge_model_load = merge_video(
            args.result_dir,
            slide_image_dir,
            speech_save_dir,
            script_path=script_path,
            merge_tmp_dir=merge_tmp_dir,
            merged_video_path=merge_stage1_path,
            subtitled_video_path=merge_stage2_path,
            speech_verify_path=speech_verify_path,
            speech_verify_dir=speech_verify_dir,
            slide_script_path=active_slide_script_path,
        )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        duration = time.time() - start_time - (merge_model_load or 0.0)
        _record_stage_timing(
            args.result_dir,
            stage_timings,
            _stage_key("merge_video", args.model_type, args.slide_backend),
            duration,
        )
        print("Merge video took", duration, "seconds")

    if 4 in args.stages:
        from src.cursor_gen import cursor_gen_from_script_json, preload_ui_tars_pipeline
        from src.cursor_render import render_video_with_cursor_from_json

        print("========== Render cursor ==========")
        cursor_img_path = os.path.join(os.path.dirname(__file__), "src/cursor_image/red.png")
        image_size = cv2.imread(os.path.join(slide_image_dir, 'final_0.png')).shape
        size = max(image_size[0] // 6, image_size[1] // 6)
        cursor_size = size // 6
        tmp_merge_2 = merge_stage2_path
        tmp_merge_cursor = merge_stage3_path
        open(tmp_merge_cursor, 'ab').close()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        stage_start_time = time.time()

        # Cursor Generation
        os.environ["PYTHONHASHSEED"] = "random"
        resolved_ui_tars_model_path = preload_ui_tars_pipeline(args.ui_tars_model_path)
        os.environ["UI_TARS_MODEL_PATH"] = resolved_ui_tars_model_path
        cursor_start_time = time.time()
        cursor_token, cursor_model_load = cursor_gen_from_script_json(
            script_json_path=script_path,
            slide_img_dir=slide_image_dir,
            slide_audio_dir=speech_save_dir,
            cursor_save_path=cursor_save_path,
            gpu_list=args.gpu_list,
            processes_per_gpu=max(1, args.cursor_processes_per_gpu),
            alignment_processes_per_gpu=max(1, args.cursor_alignment_processes_per_gpu),
            ui_tars_model_path=resolved_ui_tars_model_path,
            speech_verify_path=speech_verify_path,
            slide_script_path=active_slide_script_path,
        )
        cursor_duration = time.time() - cursor_start_time - cursor_model_load
        _record_stage_timing(
            args.result_dir,
            stage_timings,
            _stage_key("cursor_gen", args.model_type, args.slide_backend),
            cursor_duration,
        )

        render_start_time = time.time()
        render_video_with_cursor_from_json(
            video_path=tmp_merge_2,
            out_video_path=tmp_merge_cursor,
            json_path=cursor_save_path,
            cursor_img_path=cursor_img_path,
            transition_duration=0.1,
            cursor_size=cursor_size,
        )
        render_duration = time.time() - render_start_time
        _record_stage_timing(
            args.result_dir,
            stage_timings,
            _stage_key("cursor_render", args.model_type, args.slide_backend),
            render_duration,
        )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        stage_duration = time.time() - stage_start_time
        _record_stage_timing(
            args.result_dir,
            stage_timings,
            _stage_key("stage_4_total", args.model_type, args.slide_backend),
            stage_duration,
        )
        print("Render cursor took", stage_duration, "seconds")

    if 5 in args.stages:
        from src.talking_gen import talking_gen_per_slide
        from src.pip_render import pip_render

        print("========== Generate speaker head ==========")
        os.makedirs(talking_head_dir, exist_ok=True)
        num_slide = len([f for f in os.listdir(slide_image_dir) if f.startswith('final_') and f.endswith('.png')])
        input_list = [
            (args.ref_img, os.path.join(speech_save_dir, f"{i}.wav"))
            for i in range(num_slide)
            if os.path.exists(os.path.join(speech_save_dir, f"{i}.wav"))
        ]
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        stage_start_time = time.time()
        talking_start_time = time.time()
        talking_result = talking_gen_per_slide(
            model_type=args.talking_model,
            input_list=input_list,
            save_dir=talking_head_dir,
            gpu_list=args.gpu_list,
            processes_per_gpu=max(1, args.talking_processes_per_gpu),
            liveportrait_root=args.liveportrait_root,
            liveportrait_python=args.liveportrait_python,
            liveportrait_script=args.liveportrait_script,
            ditto_root=args.ditto_root,
            ditto_python=args.ditto_python,
            ditto_script=args.ditto_script,
            ditto_data_root=args.ditto_data_root,
            ditto_cfg_pkl=args.ditto_cfg_pkl,
        )
        talking_model_load = talking_result[1] if isinstance(talking_result, tuple) else 0.0
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        talking_duration = time.time() - talking_start_time - talking_model_load
        _record_stage_timing(
            args.result_dir,
            stage_timings,
            _stage_key("talking_gen", args.model_type, args.slide_backend),
            talking_duration,
        )

        print("========== Overlay talking head (PiP) ==========")
        input_video = merge_stage3_path
        if not os.path.exists(input_video):
            input_video = merge_stage2_path
        pip_start_time = time.time()
        pip_render(
            slide_video_path=input_video,
            talking_head_dir=talking_head_dir,
            speech_dir=speech_save_dir,
            output_path=pip_output,
        )
        pip_duration = time.time() - pip_start_time
        _record_stage_timing(
            args.result_dir,
            stage_timings,
            _stage_key("pip_render", args.model_type, args.slide_backend),
            pip_duration,
        )
        stage_duration = time.time() - stage_start_time
        _record_stage_timing(
            args.result_dir,
            stage_timings,
            _stage_key("stage_5_total", args.model_type, args.slide_backend),
            stage_duration,
        )
        print("PiP overlay took", pip_duration, "seconds")
    _record_stage_timing(
        args.result_dir,
        stage_timings,
        _stage_key("total_runtime", args.model_type, args.slide_backend),
        time.time() - pipeline_start_time,
    )
