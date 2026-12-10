# Author: jingqiwu2020@163.com
import os
import hashlib
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from glob import glob
from os import path

sys.path.insert(0, "hallo2")


def _speaker_name(ref_img_path):
    return path.splitext(path.basename(ref_img_path))[0]


def _merge_video_path(save_dir, slide_idx, ref_img_path):
    return path.join(save_dir, str(slide_idx), _speaker_name(ref_img_path), "merge_video.mp4")


def _is_valid_video_file(video_path):
    if not path.exists(video_path) or path.getsize(video_path) == 0:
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


def _is_output_fresh(output_path, input_paths):
    if not _is_valid_video_file(output_path):
        return False
    try:
        output_mtime = path.getmtime(output_path)
    except OSError:
        return False

    for input_path in input_paths:
        if not input_path or not path.exists(input_path):
            continue
        try:
            if output_mtime + 1e-6 < path.getmtime(input_path):
                return False
        except OSError:
            return False
    return True


def _find_fresh_output(merge_path, ref_img_path, audio_path):
    candidates = [
        merge_path,
        path.splitext(merge_path)[0] + ".mkv",
    ]
    for candidate in candidates:
        if _is_output_fresh(candidate, [ref_img_path, audio_path]):
            return candidate
    return None


def _collect_pending_tasks(input_list, save_dir):
    task_list = []
    for idx, (ref_img_path, audio_path) in enumerate(input_list):
        merge_path = _merge_video_path(save_dir, idx, ref_img_path)
        if _find_fresh_output(merge_path, ref_img_path, audio_path) is None:
            task_list.append((idx, ref_img_path, audio_path, merge_path))
    return task_list


def _collect_pending_ditto_tasks(input_list, save_dir):
    task_list = []
    for idx, (ref_img_path, audio_path) in enumerate(input_list):
        merge_path = _merge_video_path(save_dir, idx, ref_img_path)
        fresh_output = _find_fresh_output(merge_path, ref_img_path, audio_path)
        if fresh_output and fresh_output.endswith(".mkv"):
            _delete_file_if_exists(merge_path)
            continue
        task_list.append((idx, ref_img_path, audio_path, merge_path))
    return task_list


def _detect_liveportrait_root(project_root, explicit_root=None):
    candidates = [
        explicit_root,
        os.environ.get("LIVEPORTRAIT_ROOT"),
        path.join(project_root, "LivePortrait"),
        path.join(project_root, "liveportrait"),
    ]
    for candidate in candidates:
        if candidate and path.isdir(candidate):
            return path.abspath(candidate)
    return None


def _resolve_liveportrait_script(liveportrait_root, explicit_script=None):
    candidates = [
        explicit_script,
        os.environ.get("LIVEPORTRAIT_SCRIPT"),
        path.join(liveportrait_root, "inference.py"),
        path.join(liveportrait_root, "src", "inference.py"),
    ]
    for candidate in candidates:
        if candidate and path.isfile(candidate):
            return path.abspath(candidate)
    raise FileNotFoundError(
        "LivePortrait inference script was not found. "
        "Set --liveportrait_script or LIVEPORTRAIT_SCRIPT explicitly."
    )


def _find_latest_mp4(candidate_dirs, started_at):
    mp4_files = []
    for candidate_dir in candidate_dirs:
        if not candidate_dir or not path.isdir(candidate_dir):
            continue
        mp4_files.extend(glob(path.join(candidate_dir, "**", "*.mp4"), recursive=True))

    if not mp4_files:
        return None

    recent_files = [p for p in mp4_files if path.getmtime(p) >= started_at - 1]
    pool = recent_files if recent_files else mp4_files
    return max(pool, key=path.getmtime)


def _copy_to_merge_video(source_video, merge_path):
    os.makedirs(path.dirname(merge_path), exist_ok=True)
    if path.abspath(source_video) != path.abspath(merge_path):
        shutil.copy2(source_video, merge_path)
    elif not path.exists(merge_path):
        open(merge_path, 'ab').close()
    return merge_path


def _video_debug_state(video_path):
    exists = path.exists(video_path)
    size = path.getsize(video_path) if exists else 0
    return f"exists={exists}, size={size}, valid={_is_valid_video_file(video_path)}"


def _copy_to_merge_video_with_validation(source_video, merge_path, attempts=5, delay_sec=1.0):
    if not _is_valid_video_file(source_video):
        raise RuntimeError(
            f"Refusing to copy invalid source video: {source_video} ({_video_debug_state(source_video)})"
        )

    last_dest_state = None
    for attempt in range(attempts):
        _copy_to_merge_video(source_video, merge_path)
        if _is_valid_video_file(merge_path):
            return merge_path
        last_dest_state = _video_debug_state(merge_path)
        if attempt + 1 < attempts:
            time.sleep(delay_sec)

    raise RuntimeError(
        "Copied a valid video but the destination file never became probeable. "
        f"source={source_video} ({_video_debug_state(source_video)}), "
        f"dest={merge_path} ({last_dest_state})"
    )


def _delete_file_if_exists(file_path):
    if path.exists(file_path):
        os.remove(file_path)


def _ensure_local_mkv_from_mp4(local_output_path):
    local_mkv_path = path.splitext(local_output_path)[0] + ".mkv"
    _delete_file_if_exists(local_mkv_path)
    result = subprocess.run(
        [
            "ffmpeg", "-y",
            "-i", local_output_path,
            "-c", "copy",
            local_mkv_path,
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0 or not _is_valid_video_file(local_mkv_path):
        raise RuntimeError(
            "Failed to remux Ditto mp4 output into mkv. "
            f"stdout={(result.stdout or '').strip()} stderr={(result.stderr or '').strip()}"
        )
    return local_mkv_path


def _detect_ditto_root(project_root, explicit_root=None):
    candidates = [
        explicit_root,
        os.environ.get("DITTO_ROOT"),
        path.join(project_root, "ditto-talkinghead"),
        path.join(project_root, "Ditto"),
        path.join(project_root, "ditto"),
    ]
    for candidate in candidates:
        if candidate and path.isdir(candidate):
            return path.abspath(candidate)
    return None


def _resolve_ditto_script(ditto_root, explicit_script=None):
    candidates = [
        explicit_script,
        os.environ.get("DITTO_SCRIPT"),
        path.join(ditto_root, "inference.py"),
    ]
    for candidate in candidates:
        if candidate and path.isfile(candidate):
            return path.abspath(candidate)
    raise FileNotFoundError(
        "Ditto inference script was not found. "
        "Set --ditto_script or DITTO_SCRIPT explicitly."
    )


def _resolve_ditto_data_root(ditto_root, explicit_data_root=None):
    base_dirs = [
        path.join(ditto_root, "checkpoints"),
        path.join(ditto_root, "checkponits"),
    ]
    candidates = [
        explicit_data_root,
        os.environ.get("DITTO_DATA_ROOT"),
    ]
    for base_dir in base_dirs:
        candidates.extend([
            path.join(base_dir, "ditto_pytorch"),
            path.join(base_dir, "ditto_trt_Ampere_Plus"),
            path.join(base_dir, "ditto_trt_Ampera_Plus"),
            path.join(base_dir, "ditto_trt_custom"),
            path.join(base_dir, "ditto_onnx"),
        ])
    for candidate in candidates:
        if candidate and path.isdir(candidate):
            return path.abspath(candidate)
    raise FileNotFoundError(
        "Ditto model directory was not found. "
        "Set --ditto_data_root or DITTO_DATA_ROOT explicitly."
    )


def _resolve_ditto_cfg_pkl(ditto_root, data_root, explicit_cfg_pkl=None):
    if explicit_cfg_pkl and path.isfile(explicit_cfg_pkl):
        return path.abspath(explicit_cfg_pkl)

    env_cfg = os.environ.get("DITTO_CFG_PKL")
    if env_cfg and path.isfile(env_cfg):
        return path.abspath(env_cfg)

    cfg_dirs = [
        path.join(ditto_root, "checkpoints", "ditto_cfg"),
        path.join(ditto_root, "checkponits", "ditto_cfg"),
    ]
    data_root_name = path.basename(path.abspath(data_root))
    candidates = []
    for cfg_dir in cfg_dirs:
        if "pytorch" in data_root_name.lower():
            candidates.append(path.join(cfg_dir, "v0.4_hubert_cfg_pytorch.pkl"))
        else:
            candidates.extend([
                path.join(cfg_dir, "v0.4_hubert_cfg_trt.pkl"),
                path.join(cfg_dir, "v0.4_hubert_cfg_pytorch.pkl"),
            ])

    for candidate in candidates:
        if path.isfile(candidate):
            return path.abspath(candidate)
    raise FileNotFoundError(
        "Ditto cfg_pkl was not found. "
        "Set --ditto_cfg_pkl or DITTO_CFG_PKL explicitly."
    )


def _run_ditto_inference(source_image, driving_audio, merge_path, gpu_id, ditto_root,
                         ditto_python=None, ditto_script=None, ditto_data_root=None, ditto_cfg_pkl=None):
    python_bin = ditto_python or os.environ.get("DITTO_PYTHON") or sys.executable
    script_path = _resolve_ditto_script(ditto_root, explicit_script=ditto_script)
    data_root = _resolve_ditto_data_root(ditto_root, explicit_data_root=ditto_data_root)
    cfg_pkl = _resolve_ditto_cfg_pkl(ditto_root, data_root, explicit_cfg_pkl=ditto_cfg_pkl)

    merge_mkv_path = path.splitext(merge_path)[0] + ".mkv"
    os.makedirs(path.dirname(merge_mkv_path), exist_ok=True)
    _delete_file_if_exists(merge_path)
    _delete_file_if_exists(merge_mkv_path)

    run_key = hashlib.md5(merge_mkv_path.encode("utf-8")).hexdigest()[:12]
    local_output_dir = path.join(ditto_root, ".tmp_outputs", run_key)
    os.makedirs(local_output_dir, exist_ok=True)
    local_output_path = path.join(local_output_dir, path.basename(merge_path))
    local_tmp_path = local_output_path + ".tmp.mkv"
    local_remux_mkv_path = path.splitext(local_output_path)[0] + ".mkv"
    for candidate in (local_output_path, local_tmp_path, local_remux_mkv_path):
        _delete_file_if_exists(candidate)

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    cmd = [
        python_bin,
        script_path,
        "--data_root", data_root,
        "--cfg_pkl", cfg_pkl,
        "--audio_path", driving_audio,
        "--source_path", source_image,
        "--output_path", local_output_path,
    ]
    print(f"[talking_gen] Ditto cmd: {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=ditto_root, env=env)
    if result.returncode != 0:
        raise RuntimeError(f"Ditto inference failed with exit code {result.returncode}")

    copy_errors = []
    candidate_mkv_sources = []
    if _is_valid_video_file(local_tmp_path):
        candidate_mkv_sources.append(local_tmp_path)
    elif _is_valid_video_file(local_output_path):
        try:
            candidate_mkv_sources.append(_ensure_local_mkv_from_mp4(local_output_path))
        except Exception as exc:
            copy_errors.append(f"local mp4 remux failed: {exc}")

    for local_mkv_source in candidate_mkv_sources:
        try:
            _copy_to_merge_video_with_validation(local_mkv_source, merge_mkv_path)
            _delete_file_if_exists(merge_path)
            return merge_mkv_path
        except Exception as exc:
            copy_errors.append(f"mkv copy failed: {exc}")

    raise RuntimeError(
        "Ditto inference finished but no usable mkv output reached the destination. "
        f"local_mp4={local_output_path} ({_video_debug_state(local_output_path)}), "
        f"local_tmp_mkv={local_tmp_path} ({_video_debug_state(local_tmp_path)}), "
        f"local_remux_mkv={local_remux_mkv_path} ({_video_debug_state(local_remux_mkv_path)}), "
        f"dest_mp4={merge_path} ({_video_debug_state(merge_path)}), "
        f"dest_mkv={merge_mkv_path} ({_video_debug_state(merge_mkv_path)}), "
        f"copy_errors={copy_errors or 'none'}"
    )


def _run_ditto_tasks_for_gpu(gpu_id, task_list, ditto_root, ditto_python=None, ditto_script=None,
                             ditto_data_root=None, ditto_cfg_pkl=None, processes_per_gpu=1):
    worker_count = max(1, min(processes_per_gpu, len(task_list))) if task_list else 1

    def _run_single(task):
        idx, ref_img_path, audio_path, merge_path = task
        print(f"[talking_gen] Ditto slide {idx} on GPU {gpu_id} ...")
        result_path = _run_ditto_inference(
            source_image=ref_img_path,
            driving_audio=audio_path,
            merge_path=merge_path,
            gpu_id=gpu_id,
            ditto_root=ditto_root,
            ditto_python=ditto_python,
            ditto_script=ditto_script,
            ditto_data_root=ditto_data_root,
            ditto_cfg_pkl=ditto_cfg_pkl,
        )
        return idx, result_path

    if worker_count == 1:
        return [_run_single(task) for task in task_list]

    results_by_index = {}
    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        future_to_order = {
            executor.submit(_run_single, task): order
            for order, task in enumerate(task_list)
        }
        for future in as_completed(future_to_order):
            order = future_to_order[future]
            results_by_index[order] = future.result()

    return [results_by_index[order] for order in range(len(task_list))]


def _run_liveportrait_tasks_for_gpu(gpu_id, task_list, liveportrait_root,
                                    liveportrait_python=None, liveportrait_script=None,
                                    processes_per_gpu=1):
    worker_count = max(1, min(processes_per_gpu, len(task_list))) if task_list else 1

    def _run_single(task):
        idx, ref_img_path, audio_path, merge_path = task
        print(f"[talking_gen] LivePortrait slide {idx} on GPU {gpu_id} ...")
        result_path = _run_liveportrait_inference(
            source_image=ref_img_path,
            driving_audio=audio_path,
            merge_path=merge_path,
            gpu_id=gpu_id,
            liveportrait_root=liveportrait_root,
            liveportrait_python=liveportrait_python,
            liveportrait_script=liveportrait_script,
        )
        return idx, result_path

    if worker_count == 1:
        return [_run_single(task) for task in task_list]

    results_by_index = {}
    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        future_to_order = {
            executor.submit(_run_single, task): order
            for order, task in enumerate(task_list)
        }
        for future in as_completed(future_to_order):
            order = future_to_order[future]
            results_by_index[order] = future.result()

    return [results_by_index[order] for order in range(len(task_list))]


def _run_liveportrait_inference(source_image, driving_audio, merge_path, gpu_id,
                                liveportrait_root, liveportrait_python=None, liveportrait_script=None):
    python_bin = liveportrait_python or os.environ.get("LIVEPORTRAIT_PYTHON") or sys.executable
    script_path = _resolve_liveportrait_script(liveportrait_root, explicit_script=liveportrait_script)
    slide_dir = path.dirname(merge_path)
    explicit_output_dir = path.join(slide_dir, "liveportrait_output")
    os.makedirs(explicit_output_dir, exist_ok=True)

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    base_cmd = [python_bin, script_path, "-s", source_image, "-d", driving_audio]
    command_candidates = [
        base_cmd + ["--output_dir", explicit_output_dir],
        base_cmd + ["--output-dir", explicit_output_dir],
        base_cmd + ["-o", explicit_output_dir],
        base_cmd,
    ]

    candidate_dirs = [
        explicit_output_dir,
        path.join(explicit_output_dir, "animations"),
        path.join(liveportrait_root, "animations"),
        path.join(liveportrait_root, "results"),
        slide_dir,
    ]

    last_error = None
    for cmd in command_candidates:
        started_at = time.time()
        print(f"[talking_gen] LivePortrait cmd: {' '.join(cmd)}")
        result = subprocess.run(
            cmd,
            cwd=liveportrait_root,
            env=env,
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            last_error = RuntimeError((result.stderr or result.stdout or "").strip())
            continue

        generated_video = _find_latest_mp4(candidate_dirs, started_at)
        if generated_video:
            return _copy_to_merge_video(generated_video, merge_path)

        last_error = RuntimeError(
            "LivePortrait finished but no mp4 output was found. "
            "If your build writes elsewhere, pass --liveportrait_script or adjust the adapter."
        )

    raise RuntimeError(
        "LivePortrait inference failed. "
        "If your LivePortrait build does not accept wav driving input directly, "
        "you need an audio-capable fork or an additional audio-to-driving-video step. "
        f"Last error: {last_error}"
    )


def run_hallo2_inference(args):
    source_image, driving_audio, save_video_dir, gpu_id, config_path, script_path = args
    print(source_image, driving_audio, save_video_dir, gpu_id, config_path, script_path)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    audio_basename = os.path.splitext(os.path.basename(driving_audio))[0]
    save_path = os.path.join(save_video_dir, f"{audio_basename}")
    config_bak = config_path.replace(".yaml", "_{}.yaml".format(audio_basename))
    shutil.copy(config_path, config_bak)
    print(save_path, config_bak)

    updated_lines = []
    with open(config_bak, "r") as f:
        lines = f.readlines()
    for line in lines:
        if line.strip().startswith("save_path:"):
            updated_lines.append(f"save_path: {save_path}\n")
        else:
            updated_lines.append(line)
    with open(config_bak, "w") as f:
        f.writelines(updated_lines)

    cmd = [
        sys.executable, script_path,
        "--config", config_bak,
        "--source_image", source_image,
        "--driving_audio", driving_audio,
    ]
    result = subprocess.run(cmd, env=env)

    os.remove(config_bak)
    return result


def talking_gen_per_slide(model_type, input_list, save_dir, gpu_list, env_path=None,
                          processes_per_gpu=1,
                          liveportrait_root=None, liveportrait_python=None, liveportrait_script=None,
                          ditto_root=None, ditto_python=None, ditto_script=None,
                          ditto_data_root=None, ditto_cfg_pkl=None):
    gpu_list = gpu_list or [0]
    num_gpu = len(gpu_list)
    print(gpu_list)
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    task_list = _collect_pending_ditto_tasks(input_list, save_dir) if model_type == "ditto" else _collect_pending_tasks(input_list, save_dir)
    if not task_list:
        return []

    if model_type == "hallo2":
        config_path = os.path.join(project_root, 'hallo2/configs/inference/long.yaml')
        script_path = os.path.join(project_root, 'hallo2/scripts/inference_long.py')

        # Load model once, then run all slides serially on the same GPU
        import argparse
        sys.path.insert(0, os.path.join(project_root, 'hallo2'))
        from scripts.inference_long import load_model, inference_process, merge_videos
        from pathlib import Path

        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_list[0])
        print(f"[talking_gen] loading model once on GPU {gpu_list[0]} ...")
        t0 = time.time()
        preloaded = load_model(config_path)
        model_load_time = time.time() - t0

        results = []
        for idx, ref_img_path, audio_path, merge_path in task_list:
            print(f"[talking_gen] slide {idx} ...")
            slide_save_dir = path.join(save_dir, str(idx))
            os.makedirs(slide_save_dir, exist_ok=True)

            # Build a minimal args namespace
            args = argparse.Namespace(
                config=config_path,
                source_image=ref_img_path,
                driving_audio=audio_path,
                save_path=slide_save_dir,
                pose_weight=None, face_weight=None,
                lip_weight=None, face_expand_ratio=None,
                audio_ckpt_dir=None,
            )
            seg_path = inference_process(args, preloaded=preloaded)
            merge_out = path.join(Path(seg_path).parent, "merge_video.mp4")
            open(merge_out, 'w').close()  # pre-create for network mount
            merge_videos(seg_path, merge_out)
            if path.abspath(merge_out) != path.abspath(merge_path):
                results.append(_copy_to_merge_video(merge_out, merge_path))
            else:
                results.append(merge_out)
        return results, model_load_time

    if model_type == "ditto":
        ditto_root = _detect_ditto_root(project_root, explicit_root=ditto_root)
        if not ditto_root:
            raise FileNotFoundError(
                "Ditto repo was not found. Set --ditto_root or DITTO_ROOT, "
                "or place the repo at ./ditto-talkinghead, ./Ditto, or ./ditto."
            )

        python_bin = ditto_python or env_path
        tasks_by_gpu = {gpu_id: [] for gpu_id in gpu_list}
        for task_offset, task in enumerate(task_list):
            gpu_id = gpu_list[task_offset % num_gpu]
            tasks_by_gpu[gpu_id].append(task)

        indexed_results = {}
        with ThreadPoolExecutor(max_workers=num_gpu) as executor:
            future_to_gpu = {
                executor.submit(
                    _run_ditto_tasks_for_gpu,
                    gpu_id,
                    gpu_tasks,
                    ditto_root,
                    python_bin,
                    ditto_script,
                    ditto_data_root,
                    ditto_cfg_pkl,
                    max(1, processes_per_gpu),
                ): gpu_id
                for gpu_id, gpu_tasks in tasks_by_gpu.items()
                if gpu_tasks
            }
            for future in as_completed(future_to_gpu):
                gpu_id = future_to_gpu[future]
                try:
                    for slide_idx, result_path in future.result():
                        indexed_results[slide_idx] = result_path
                except Exception as exc:
                    raise RuntimeError(f"Ditto worker on GPU {gpu_id} failed: {exc}") from exc

        return [indexed_results[idx] for idx, *_ in task_list]

    if model_type == "liveportrait":
        liveportrait_root = _detect_liveportrait_root(project_root, explicit_root=liveportrait_root)
        if not liveportrait_root:
            raise FileNotFoundError(
                "LivePortrait repo was not found. Set --liveportrait_root or LIVEPORTRAIT_ROOT, "
                "or place the repo at ./LivePortrait or ./liveportrait."
            )

        python_bin = liveportrait_python or env_path
        tasks_by_gpu = {gpu_id: [] for gpu_id in gpu_list}
        for task_offset, task in enumerate(task_list):
            gpu_id = gpu_list[task_offset % num_gpu]
            tasks_by_gpu[gpu_id].append(task)

        indexed_results = {}
        with ThreadPoolExecutor(max_workers=num_gpu) as executor:
            future_to_gpu = {
                executor.submit(
                    _run_liveportrait_tasks_for_gpu,
                    gpu_id,
                    gpu_tasks,
                    liveportrait_root,
                    python_bin,
                    liveportrait_script,
                    max(1, processes_per_gpu),
                ): gpu_id
                for gpu_id, gpu_tasks in tasks_by_gpu.items()
                if gpu_tasks
            }
            for future in as_completed(future_to_gpu):
                gpu_id = future_to_gpu[future]
                try:
                    for slide_idx, result_path in future.result():
                        indexed_results[slide_idx] = result_path
                except Exception as exc:
                    raise RuntimeError(f"LivePortrait worker on GPU {gpu_id} failed: {exc}") from exc

        return [indexed_results[idx] for idx, *_ in task_list]

    raise ValueError(f"Unsupported talking model: {model_type}")
