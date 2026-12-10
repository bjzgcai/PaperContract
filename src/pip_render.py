# Author: jingqiwu2020@163.com
"""
将 talking head 视频以画中画（PiP）方式叠加到 slide 视频上。

流程：
1. 读取每个 slide 对应的语音时长，计算各 slide 在 slide 视频中的时间区间
2. 对每个 slide，截取对应时间段的 slide 视频片段，叠加对应的 talking head 视频
3. 拼接所有片段为最终视频

talking head 位置：右下角，圆形裁剪，大小为 slide 高度的 25%
"""
import os
import shutil
import subprocess
import tempfile
import time
import soundfile as sf


def get_audio_duration(wav_path):
    return sf.info(wav_path).duration


def _is_valid_video_file(video_path):
    if not os.path.exists(video_path) or os.path.getsize(video_path) == 0:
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


def _select_talking_head_video(talking_head_dir, idx):
    mp4_path = os.path.join(talking_head_dir, str(idx), "ref_img", "merge_video.mp4")
    mkv_path = os.path.join(talking_head_dir, str(idx), "ref_img", "merge_video.mkv")

    if _is_valid_video_file(mp4_path):
        return mp4_path
    if _is_valid_video_file(mkv_path):
        if os.path.exists(mp4_path) and os.path.getsize(mp4_path) > 0:
            print(f"[pip_render] slide {idx}: invalid mp4 detected, falling back to mkv")
        return mkv_path
    return None


def _copy_video_with_validation(source_path, output_path, attempts=5, delay_sec=1.0):
    if not _is_valid_video_file(source_path):
        raise RuntimeError(f"[pip_render] local output is invalid before copy: {source_path}")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    for attempt in range(attempts):
        shutil.copy2(source_path, output_path)
        if _is_valid_video_file(output_path):
            return output_path
        if attempt + 1 < attempts:
            time.sleep(delay_sec)

    raise RuntimeError(f"[pip_render] copied output is still invalid: {output_path}")


def overlay_pip_ffmpeg(slide_video, talking_head_video, output_path,
                       pip_size_ratio=0.25, position="bottomright", margin=20):
    """
    用 ffmpeg 将 talking_head_video 叠加到 slide_video 右下角（圆形裁剪）。
    两个视频帧率可以不同，ffmpeg 自动处理。
    """
    # 获取 slide 视频尺寸
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height",
         "-of", "csv=p=0", slide_video],
        capture_output=True, text=True
    )
    w, h = map(int, probe.stdout.strip().split(","))
    pip_size = int(h * pip_size_ratio)

    if position == "bottomright":
        x = w - pip_size
        y = h - pip_size
    elif position == "bottomleft":
        x = 0
        y = h - pip_size
    else:
        x = w - pip_size
        y = h - pip_size

    r = pip_size // 2
    # 矩形 PiP
    filter_complex = (
        f"[1:v]scale={pip_size}:{pip_size}[pip_scaled];"
        f"[0:v][pip_scaled]overlay={x}:{y}[vout]"
    )

    cmd = [
        "ffmpeg", "-y",
        "-i", slide_video,
        "-i", talking_head_video,
        "-filter_complex", filter_complex,
        "-map", "[vout]",
        "-map", "0:a",
        "-c:v", "libx264", "-preset", "fast", "-crf", "18",
        "-c:a", "aac", "-b:a", "128k",
        output_path
    ]
    subprocess.run(cmd, check=True)


def pip_render(slide_video_path, talking_head_dir, speech_dir, output_path,
               pip_size_ratio=0.25, margin=20):
    """
    主函数：逐 slide 叠加 talking head，拼接为最终视频。

    Args:
        slide_video_path: slide 视频路径（含音频）
        talking_head_dir: talking head 目录，结构为 {idx}/ref_img/merge_video.mp4
        speech_dir: 语音目录，结构为 {idx}.wav
        output_path: 输出视频路径
        pip_size_ratio: talking head 大小占 slide 高度的比例
        margin: 距边缘像素
    """
    # 收集各 slide 的语音时长，计算时间区间
    wav_files = sorted(
        [f for f in os.listdir(speech_dir) if f.endswith('.wav')],
        key=lambda x: int(os.path.splitext(x)[0])
    )
    num_slides = len(wav_files)

    durations = []
    for wf in wav_files:
        durations.append(get_audio_duration(os.path.join(speech_dir, wf)))

    # 计算每个 slide 的起止时间（基于 slide 视频的帧率）
    starts = []
    t = 0.0
    for d in durations:
        starts.append(t)
        t += d

    tmpdir = tempfile.mkdtemp()
    segment_paths = []

    for idx in range(num_slides):
        th_path = _select_talking_head_video(talking_head_dir, idx)
        if not th_path:
            print(f"[pip_render] slide {idx}: no valid talking head, using slide only")
            seg_out = os.path.join(tmpdir, f"seg_{idx:04d}.mp4")
            start = starts[idx]
            dur = durations[idx]
            cmd = [
                "ffmpeg", "-y",
                "-ss", str(start), "-t", str(dur),
                "-i", slide_video_path,
                "-c:v", "libx264", "-preset", "fast", "-crf", "18",
                "-c:a", "aac", "-b:a", "128k",
                seg_out
            ]
            subprocess.run(cmd, check=True)
        else:
            print(f"[pip_render] slide {idx}: overlaying talking head from {th_path}")
            # 先截取 slide 片段
            slide_seg = os.path.join(tmpdir, f"slide_{idx:04d}.mp4")
            start = starts[idx]
            dur = durations[idx]
            cmd = [
                "ffmpeg", "-y",
                "-ss", str(start), "-t", str(dur),
                "-i", slide_video_path,
                "-c:v", "libx264", "-preset", "fast", "-crf", "18",
                "-c:a", "aac", "-b:a", "128k",
                slide_seg
            ]
            subprocess.run(cmd, check=True)

            seg_out = os.path.join(tmpdir, f"seg_{idx:04d}.mp4")
            overlay_pip_ffmpeg(slide_seg, th_path, seg_out,
                               pip_size_ratio=pip_size_ratio, margin=margin)

        segment_paths.append(seg_out)

    # 拼接所有片段
    list_txt = os.path.join(tmpdir, "list.txt")
    with open(list_txt, "w") as f:
        for p in segment_paths:
            f.write(f"file '{p}'\n")

    local_output_path = os.path.join(tmpdir, "final_pip.mp4")
    cmd = [
        "ffmpeg", "-y",
        "-f", "concat", "-safe", "0",
        "-i", list_txt,
        "-c:v", "libx264", "-preset", "fast", "-crf", "18",
        "-c:a", "aac", "-b:a", "128k",
        local_output_path
    ]
    subprocess.run(cmd, check=True)
    if not _is_valid_video_file(local_output_path):
        raise RuntimeError(f"[pip_render] generated invalid local output: {local_output_path}")
    _copy_video_with_validation(local_output_path, output_path)
    print(f"[pip_render] done: {output_path}")
