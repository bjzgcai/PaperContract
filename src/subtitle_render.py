# Author: jingqiwu2020@163.com
import json
import os
import re
import shutil
import subprocess
import textwrap
from collections import Counter
from difflib import SequenceMatcher

import numpy as np
from moviepy.editor import VideoFileClip, CompositeVideoClip, ImageClip
from PIL import Image, ImageDraw, ImageFont


def create_subtitle_image(text, font_size=48,
                          font_path="templates/1/LiberationSans-Regular.ttf", max_width=800):
    """创建带换行处理的字幕图像"""
    font_size = int(font_size)
    try:
        font = ImageFont.truetype(font_path, font_size)
    except:
        print(f"[Warning] Failed to load font from '{font_path}'")
        try:
            font = ImageFont.load_default(size=font_size)
        except TypeError:
            font = ImageFont.load_default()

    # 1. 计算每行最大字符数（基于字体和最大宽度）
    # 先计算单个字符的大致宽度
    avg_char_width = font.getbbox("M")[2]  # 'M' 通常是最宽的字母
    max_chars_per_line = int(max_width / avg_char_width * 1.5)  # 150%宽度作为安全边界


    # 2. 文本换行处理
    wrapped_lines = []
    for line in text.split('\n'):
        wrapped_lines.extend(textwrap.wrap(line, width=max_chars_per_line))

    # 3. 计算总高度和最大宽度
    line_height = font_size * 1.2  # 1.2倍行高
    total_height = len(wrapped_lines) * line_height
    max_line_width = 0

    # 计算每行宽度
    for line in wrapped_lines:
        bbox = font.getbbox(line)
        line_width = bbox[2] - bbox[0]
        max_line_width = max(max_line_width, line_width)

    # 4. 创建图像
    padding = 20
    box_w = int(min(max_line_width + 2 * padding, max_width))
    box_h = int(total_height + 2 * padding)

    img = Image.new("RGBA", (box_w, box_h), (0, 0, 0, 160))
    draw = ImageDraw.Draw(img)

    # 5. 绘制多行文本
    for i, line in enumerate(wrapped_lines):
        y_pos = padding + i * line_height
        draw.text((padding, y_pos), line, font=font, fill=(255, 255, 255, 255))

    return img


def _tokenize_words(text):
    return re.findall(r"\b[\w']+\b", (text or "").lower())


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


def _evenly_split_text_timings(texts, audio_length):
    if not texts:
        return []
    step = audio_length / max(len(texts), 1)
    result = []
    for idx, text in enumerate(texts):
        result.append({
            "start": round(idx * step, 4),
            "end": round((idx + 1) * step, 4),
            "text": text,
        })
    result[0]["start"] = 0.0
    result[-1]["end"] = round(audio_length, 4)
    return result


def _collect_aligned_words(aligned_result):
    words = []
    for seg in aligned_result.get("segments", []):
        for w in seg.get("words", []):
            word = (w.get("word") or "").strip()
            if not word:
                continue
            words.append({
                "word": word,
                "start": w.get("start"),
                "end": w.get("end"),
                "score": w.get("score"),
            })
    return words


def _hydrate_missing_word_timestamps(words, audio_duration):
    hydrated = [dict(word) for word in words]
    if not hydrated:
        return hydrated

    known_indices = [
        idx for idx, word in enumerate(hydrated)
        if word.get("start") is not None and word.get("end") is not None
    ]
    if not known_indices:
        step = audio_duration / max(len(hydrated), 1)
        for idx, word in enumerate(hydrated):
            word["start"] = round(idx * step, 4)
            word["end"] = round((idx + 1) * step, 4)
        hydrated[-1]["end"] = round(audio_duration, 4)
        return hydrated

    first_known = known_indices[0]
    if first_known > 0:
        boundary = float(hydrated[first_known]["start"] or 0.0)
        step = boundary / max(first_known, 1)
        for idx in range(first_known):
            hydrated[idx]["start"] = round(idx * step, 4)
            hydrated[idx]["end"] = round((idx + 1) * step, 4)

    for left_idx, right_idx in zip(known_indices, known_indices[1:]):
        gap = right_idx - left_idx - 1
        if gap <= 0:
            continue
        left_end = float(hydrated[left_idx]["end"])
        right_start = float(hydrated[right_idx]["start"])
        span = max(right_start - left_end, 0.0)
        step = span / (gap + 1)
        for offset, idx in enumerate(range(left_idx + 1, right_idx), start=1):
            start = left_end + step * (offset - 1)
            end = left_end + step * offset
            hydrated[idx]["start"] = round(start, 4)
            hydrated[idx]["end"] = round(end, 4)

    last_known = known_indices[-1]
    if last_known < len(hydrated) - 1:
        boundary = float(hydrated[last_known]["end"] or 0.0)
        step = max(audio_duration - boundary, 0.0) / max(len(hydrated) - last_known - 1, 1)
        for offset, idx in enumerate(range(last_known + 1, len(hydrated)), start=1):
            start = boundary + step * (offset - 1)
            end = boundary + step * offset
            hydrated[idx]["start"] = round(start, 4)
            hydrated[idx]["end"] = round(end, 4)

    hydrated[0]["start"] = 0.0 if hydrated[0].get("start") is None else round(float(hydrated[0]["start"]), 4)
    for idx, word in enumerate(hydrated):
        if word.get("start") is None:
            word["start"] = hydrated[idx - 1]["end"] if idx > 0 else 0.0
        if word.get("end") is None:
            if idx + 1 < len(hydrated):
                word["end"] = hydrated[idx + 1]["start"]
            else:
                word["end"] = audio_duration
        if word["end"] < word["start"]:
            word["end"] = word["start"]
        word["start"] = round(float(word["start"]), 4)
        word["end"] = round(float(word["end"]), 4)
    hydrated[-1]["end"] = round(audio_duration, 4)
    return hydrated


def _chunk_text_by_words(text, max_words):
    tokens = (text or "").split()
    if not tokens:
        return []
    return [
        " ".join(tokens[idx: idx + max_words])
        for idx in range(0, len(tokens), max_words)
    ]


def _sequence_match_count(left_tokens, right_tokens):
    if not left_tokens or not right_tokens:
        return 0
    matcher = SequenceMatcher(a=left_tokens, b=right_tokens)
    return sum(block.size for block in matcher.get_matching_blocks())


def _counter_delta_list(counter_obj, limit=12):
    items = [
        {"word": word, "count": count}
        for word, count in sorted(counter_obj.items(), key=lambda item: (-item[1], item[0]))
        if count > 0
    ]
    return items[:limit]


def _join_segment_text(segments):
    return " ".join((seg.get("text") or "").strip() for seg in segments).strip()


def _build_script_segments(script_text, base_segments):
    words = (script_text or "").split()
    if not words:
        return []
    if not base_segments:
        return [{"start": 0.0, "end": 0.0, "text": " ".join(words)}]

    segment_word_counts = [max(1, len((seg.get("text") or "").split())) for seg in base_segments]
    total_weight = sum(segment_word_counts) or 1
    assigned_counts = []
    words_used = 0
    words_remaining = len(words)
    segments_remaining = len(base_segments)
    for count in segment_word_counts:
        if segments_remaining == 1:
            assigned = words_remaining
        else:
            assigned = max(1, round(len(words) * count / total_weight))
            assigned = min(assigned, words_remaining - (segments_remaining - 1))
        assigned_counts.append(assigned)
        words_used += assigned
        words_remaining = len(words) - words_used
        segments_remaining -= 1

    script_segments = []
    cursor = 0
    for seg, assigned in zip(base_segments, assigned_counts):
        chunk_words = words[cursor: cursor + assigned]
        cursor += assigned
        if not chunk_words:
            continue
        script_segments.append({
            "start": seg.get("start", 0.0),
            "end": seg.get("end", 0.0),
            "text": " ".join(chunk_words),
        })
    return script_segments


def build_text_timing_segments(texts, aligned_words, audio_length):
    if not texts:
        return []
    if not aligned_words:
        return _evenly_split_text_timings(texts, audio_length)

    aligned_words_num = len(aligned_words) - 1
    result = []
    current_idx = 0
    for text in texts:
        words_num = max(1, len(_tokenize_words(text)))
        start_idx = min(aligned_words_num, current_idx)
        end_idx = min(aligned_words_num, current_idx + words_num - 1)
        start = _resolve_word_time(aligned_words, start_idx, ("start", "end"))
        end = _resolve_word_time(aligned_words, end_idx, ("end", "start"))
        if start is None and result:
            start = result[-1]["end"]
        if end is None:
            end = start

        current_idx += words_num
        result.append({
            "start": start,
            "end": end,
            "text": text,
        })

    if not result:
        return result

    result[0]["start"] = 0.0 if result[0]["start"] is None else result[0]["start"]
    for idx, duration in enumerate(result):
        if duration["start"] is None:
            duration["start"] = result[idx - 1]["end"] if idx > 0 else 0.0
        if duration["end"] is None:
            if idx + 1 < len(result):
                duration["end"] = result[idx + 1]["start"]
            else:
                duration["end"] = audio_length
        if duration["end"] < duration["start"]:
            duration["end"] = duration["start"]
        duration["start"] = round(float(duration["start"]), 4)
        duration["end"] = round(float(duration["end"]), 4)
    result[-1]["end"] = round(audio_length, 4)
    return result


def _build_subtitle_segments(script_text, timing_words, audio_duration, max_words):
    if script_text and script_text.strip():
        subtitle_texts = _chunk_text_by_words(script_text, max_words)
        if subtitle_texts:
            return build_text_timing_segments(subtitle_texts, timing_words, audio_duration)

    if not timing_words:
        return []

    segments = []
    idx = 0
    while idx < len(timing_words):
        chunk = timing_words[idx: idx + max_words]
        segments.append({
            "text": " ".join(word["word"] for word in chunk),
            "start": round(float(chunk[0]["start"]), 4),
            "end": round(float(chunk[-1]["end"]), 4),
        })
        idx += max_words
    return segments


def build_fallback_subtitle_segments(script_text, audio_duration, max_words=8):
    """Build evenly timed script subtitles when speech alignment is unavailable."""
    return _build_subtitle_segments(script_text, [], audio_duration, max_words)


def build_speech_verification(
    audio_path,
    script_text=None,
    slide_index=None,
    lang="en",
    max_words=8,
    device=None,
    whisper_resources=None,
    min_script_coverage=0.65,
):
    import soundfile as sf
    import whisperx

    if whisper_resources is None:
        whisper_resources = load_whisperx_resources(lang=lang, device=device)

    model = whisper_resources["model"]
    align_model = whisper_resources["align_model"]
    metadata = whisper_resources["metadata"]
    device = whisper_resources["device"]
    audio_duration = float(sf.info(audio_path).duration)

    transcription = model.transcribe(audio_path, language=lang)
    asr_text = _join_segment_text(transcription.get("segments", []))

    raw_script_words = []
    script_alignment_coverage = 0.0
    timing_source = "asr"

    if script_text and script_text.strip():
        script_segments = _build_script_segments(script_text, transcription.get("segments", []))
        aligned_script = whisperx.align(script_segments, align_model, metadata, audio_path, device)
        raw_script_words = _collect_aligned_words(aligned_script)
        aligned_script_words = [
            word for word in raw_script_words
            if word.get("start") is not None and word.get("end") is not None
        ]
        script_alignment_coverage = (
            len(aligned_script_words) / max(len(raw_script_words), 1)
            if raw_script_words else 0.0
        )
        if raw_script_words and script_alignment_coverage >= min_script_coverage:
            timing_words = _hydrate_missing_word_timestamps(raw_script_words, audio_duration)
            timing_source = "script_aligned"
        else:
            aligned_asr = whisperx.align(transcription["segments"], align_model, metadata, audio_path, device)
            timing_words = _hydrate_missing_word_timestamps(_collect_aligned_words(aligned_asr), audio_duration)
            timing_source = "asr_projected_script"
    else:
        aligned_asr = whisperx.align(transcription["segments"], align_model, metadata, audio_path, device)
        timing_words = _hydrate_missing_word_timestamps(_collect_aligned_words(aligned_asr), audio_duration)

    subtitle_segments = _build_subtitle_segments(script_text, timing_words, audio_duration, max_words)

    script_tokens = _tokenize_words(script_text)
    asr_tokens = _tokenize_words(asr_text)
    matched_tokens = _sequence_match_count(script_tokens, asr_tokens) if script_tokens else 0
    missing_counter = Counter(script_tokens) - Counter(asr_tokens)
    extra_counter = Counter(asr_tokens) - Counter(script_tokens)
    script_match_ratio = matched_tokens / max(len(script_tokens), 1) if script_tokens else 1.0
    asr_precision = matched_tokens / max(len(asr_tokens), 1) if asr_tokens else 1.0

    verify_status = "ok"
    if script_tokens and (script_match_ratio < 0.85 or script_alignment_coverage < min_script_coverage):
        verify_status = "needs_review"

    return {
        "slide_index": slide_index,
        "audio_path": os.path.abspath(audio_path),
        "audio_duration_seconds": round(audio_duration, 4),
        "script_text": script_text or "",
        "asr_text": asr_text,
        "timing_source": timing_source,
        "timing_words": timing_words,
        "subtitle_segments": subtitle_segments,
        "verify": {
            "status": verify_status,
            "script_word_count": len(script_tokens),
            "asr_word_count": len(asr_tokens),
            "matched_word_count": matched_tokens,
            "script_match_ratio": round(script_match_ratio, 4),
            "asr_precision": round(asr_precision, 4),
            "script_alignment_coverage": round(script_alignment_coverage, 4),
            "missing_words": _counter_delta_list(missing_counter),
            "extra_words": _counter_delta_list(extra_counter),
        },
    }


def load_speech_verification_manifest(manifest_path):
    if not manifest_path or not os.path.exists(manifest_path):
        return None
    with open(manifest_path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_speech_verification_manifest(manifest_path, slides, per_slide_dir=None):
    manifest = {
        "version": 1,
        "slides": slides,
    }
    os.makedirs(os.path.dirname(os.path.abspath(manifest_path)), exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    if per_slide_dir:
        os.makedirs(per_slide_dir, exist_ok=True)
        for slide in slides:
            slide_index = slide.get("slide_index")
            if slide_index is None:
                continue
            slide_path = os.path.join(per_slide_dir, f"{int(slide_index)}.json")
            with open(slide_path, "w", encoding="utf-8") as f:
                json.dump(slide, f, indent=2, ensure_ascii=False)
    return manifest


def load_whisperx_resources(lang="en", device=None):
    import torch
    import whisperx

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    compute_type = "float16" if device == "cuda" else "int8"
    model = whisperx.load_model(
        "large-v2",
        device=device,
        compute_type=compute_type,
        language=lang,
        vad_options={"vad_onset": 0.05, "vad_offset": 0.01},
    )
    align_model, metadata = whisperx.load_align_model(language_code=lang, device=device)
    return {
        "model": model,
        "align_model": align_model,
        "metadata": metadata,
        "device": device,
        "lang": lang,
    }


def align_audio_with_script(audio_path, script_text, lang="en", max_words=8,
                             device=None, whisper_resources=None):
    """Use WhisperX to align audio with the given script text, returning word-grouped segments."""
    artifact = build_speech_verification(
        audio_path,
        script_text=script_text,
        lang=lang,
        max_words=max_words,
        device=device,
        whisper_resources=whisper_resources,
    )
    return artifact["subtitle_segments"]


def align_audio_with_whisperx(audio_path, lang="en", max_words=8, device=None, whisper_resources=None):
    """Transcribe and align audio with WhisperX, returning word-grouped segments."""
    return align_audio_with_script(audio_path, script_text=None, lang=lang,
                                   max_words=max_words, device=device,
                                   whisper_resources=whisper_resources)


def generate_subtitle_clips(segments, video_w, video_h, font_size):
    """生成带换行处理的字幕剪辑"""
    clips = []

    for seg in segments:
        # 限制最大宽度为视频宽度的80%
        max_subtitle_width = int(video_w * 0.9)

        img = create_subtitle_image(
            seg["text"],
            font_size=font_size,
            max_width=max_subtitle_width
        )

        img_array = np.array(img)

        # 计算字幕高度，确保不超出视频底部
        subtitle_height = img_array.shape[0]
        y_position = video_h - subtitle_height #- 10 

        clip = (ImageClip(img_array, ismask=False)
                .set_duration(max(1.0, seg["end"] - seg["start"]))  # 确保至少显示1秒
                .set_start(seg["start"])
                .set_position(("center", y_position)))

        clips.append(clip)

    return clips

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


def _copy_video_without_subtitles(video_path, output_path):
    output_dir = os.path.dirname(os.path.abspath(output_path))
    os.makedirs(output_dir, exist_ok=True)
    if os.path.abspath(video_path) == os.path.abspath(output_path):
        return output_path
    if os.path.exists(output_path):
        os.remove(output_path)
    shutil.copy2(video_path, output_path)
    return output_path


def add_subtitles(video_path, output_path, font_size, segments=None):
    import tempfile

    if not _is_valid_video_file(video_path):
        raise OSError(f"Subtitle input video is missing or invalid: {video_path}")

    if segments is None:
        print("[Step 1] Transcribing with WhisperX...")
        tmp_audio = tempfile.mktemp(suffix=".wav")
        probe_clip = None
        try:
            probe_clip = VideoFileClip(video_path)
            audio = probe_clip.audio
            if audio is None:
                print("[Subtitle] No audio stream found, copying video without subtitles.")
                return _copy_video_without_subtitles(video_path, output_path)
            audio.write_audiofile(tmp_audio, logger=None)
            segments = align_audio_with_whisperx(tmp_audio)
        finally:
            if probe_clip is not None:
                probe_clip.close()
            if os.path.exists(tmp_audio):
                os.remove(tmp_audio)
    else:
        print("[Step 1] Using provided segments as subtitles.")

    if not segments:
        print("[Subtitle] No subtitle segments available, copying video without subtitles.")
        return _copy_video_without_subtitles(video_path, output_path)

    print("[Step 2] Generating subtitle clips...")
    video = None
    final = None
    subs = []
    try:
        video = VideoFileClip(video_path)
        subs = generate_subtitle_clips(segments, video.w, video.h, font_size)

        print("[Step 3] Rendering final video...")
        final = CompositeVideoClip([video] + subs)
        output_dir = os.path.dirname(os.path.abspath(output_path))
        temp_audiofile = os.path.join(output_dir, "2_mergeTEMP_MPY_wvf_snd.mp4")
        if os.path.exists(temp_audiofile):
            os.remove(temp_audiofile)
        final.write_videofile(output_path, codec="libx264", audio_codec="aac", temp_audiofile=temp_audiofile)
    finally:
        if final is not None:
            final.close()
        for clip in subs:
            clip.close()
        if video is not None:
            video.close()
