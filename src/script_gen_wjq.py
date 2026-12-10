# Author: jingqiwu2020@163.com
'''
    Script Generation
'''
import json
import os
import time
import re
import sys


from functools import lru_cache
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.banana_util import ACADEMIC_SYSTEM_MSG, client_generation, safe_json_loads


DEFAULT_SCRIPT_HF_MODEL = "Qwen/Qwen2.5-7B-Instruct"
LOCAL_QWEN_ALIASES = {"qwen", "qwen2.5", "qwen2_5", "local_qwen", "local_qwen2.5"}


def find_all_tex_files(root_dir):
    tex_files = []

    # Collect all tex files first
    tex_file_paths = []
    for dirpath, dirnames, filenames in os.walk(root_dir):
        for filename in filenames:
            if filename.endswith(".tex"):
                tex_file_paths.append(os.path.join(dirpath, filename))

    # Exit if no tex files found
    if not tex_file_paths:
        print("❌ Error: No .tex files found in the directory.")
        sys.exit(1)

    # Process each tex file
    for full_path in tex_file_paths:
        try:
            with open(full_path, 'r', encoding='utf-8') as f:
                content = f.read()

            # Remove LaTeX comments (% to end of line, but not \%)
            content = re.sub(r'(?<!\\)%[^\n]*', '', content)

            # Remove lines unrelated to content (definitions, preamble commands, etc.)
            irrelevant_patterns = re.compile(
                r'^\s*\\('
                r'newcommand|renewcommand|providecommand|def|edef|gdef|xdef|let|'
                r'usepackage|RequirePackage|documentclass|LoadClass|'
                r'setlength|setcounter|addtolength|settowidth|settoheight|'
                r'geometry|pagestyle|pagenumbering|thispagestyle|'
                r'bibliographystyle|bibliography|'
                r'newtheorem|newenvironment|renewenvironment|'
                r'DeclareMathOperator|DeclareRobustCommand|'
                r'makeatletter|makeatother|'
                r'input|include(?!graphics)'
                r')[\s\[{]'
            )
            filtered_lines = [line for line in content.splitlines() if not irrelevant_patterns.match(line)]
            content = '\n'.join(filtered_lines)

            # Check for image paths in tex file and remove content with missing images
            # Common LaTeX image commands: \includegraphics{path}, \includegraphics[options]{path}
            image_patterns = [
                r'\\includegraphics(?:\[.*?\])?\{([^}]+)\}',
                r'\\pgfimage(?:\[.*?\])?\{([^}]+)\}',
            ]

            for pattern in image_patterns:
                for match in reversed(list(re.finditer(pattern, content))):
                    img_path = match.group(1).strip()

                    possible_paths = [img_path]
                    if not any(img_path.endswith(ext) for ext in ['.png', '.jpg', '.jpeg', '.pdf', '.eps']):
                        possible_paths.extend([
                            img_path + '.png',
                            img_path + '.jpg',
                            img_path + '.jpeg',
                            img_path + '.pdf',
                            img_path + '.eps'
                        ])

                    path_exists = any(
                        os.path.exists(os.path.join(root_dir, p)) for p in possible_paths
                    )

                    if not path_exists:
                        print(f"⚠️ Image not found in {full_path}: {img_path}, removing related content")
                        match_start = match.start()
                        # Try to remove enclosing figure/wrapfigure environment
                        removed = False
                        for env in ['figure', 'wrapfigure']:
                            fig_begin = content.rfind(f'\\begin{{{env}', 0, match_start)
                            if fig_begin != -1:
                                fig_end = content.find(f'\\end{{{env}}}', match_start)
                                if fig_end != -1:
                                    fig_end += len(f'\\end{{{env}}}')
                                    content = content[:fig_begin] + content[fig_end:]
                                    removed = True
                                    break
                        if not removed:
                            # Just remove the line containing the command
                            line_start = content.rfind('\n', 0, match_start) + 1
                            line_end = content.find('\n', match.end())
                            line_end = line_end if line_end != -1 else len(content)
                            content = content[:line_start] + content[line_end:]

            tex_files.append(content)

        except Exception as e:
            print(f"⚠️ Skip {full_path}: {e}")
            continue

    return tex_files
def safe_step(agent, user_msg, max_retries=5):
    for attempt in range(max_retries):
        response = agent.step(user_msg)
        if getattr(response, "msgs", None) and len(response.msgs) > 0:
            return response
        print(f"[Retry {attempt+1}/{max_retries}] Empty or invalid response, retrying...")
    raise RuntimeError(f"Agent failed after {max_retries} retries: {user_msg}")


def find_md_content(root_dir):
    """Read paper.md from root_dir (generated from PDF conversion)."""
    md_path = os.path.join(root_dir, "paper.md")
    if not os.path.isfile(md_path):
        print(f"❌ Error: No paper.md found in {root_dir}")
        sys.exit(1)
    with open(md_path, 'r', encoding='utf-8') as f:
        return f.read()


def _is_local_hf_qwen(model_name):
    normalized = (model_name or "").strip().lower()
    return (
        normalized in LOCAL_QWEN_ALIASES
        or normalized.startswith("qwen/")
        or normalized.startswith("qwen2.5")
    )


def _resolve_local_hf_model(model_name):
    if _is_local_hf_qwen(model_name):
        return (
            os.environ.get("SCRIPT_HF_MODEL_NAME")
            or os.environ.get("LOCAL_QWEN_MODEL_NAME")
            or DEFAULT_SCRIPT_HF_MODEL
        ).strip()
    return (model_name or "").strip()


def _resolve_hf_cache_dir():
    for env_key in ("HF_HOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
        value = os.environ.get(env_key)
        if value:
            return value
    return None


def _resolve_hf_token():
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")


@lru_cache(maxsize=4)
def _load_local_hf_model(model_name):
    repo_id = _resolve_local_hf_model(model_name)
    cache_dir = _resolve_hf_cache_dir()
    token = _resolve_hf_token()

    try:
        local_path = snapshot_download(
            repo_id=repo_id,
            cache_dir=cache_dir,
            token=token,
            local_files_only=True,
        )
        print(f"[script_gen] HF cache hit: {repo_id}")
    except Exception:
        print(f"[script_gen] Downloading HF model: {repo_id}")
        local_path = snapshot_download(
            repo_id=repo_id,
            cache_dir=cache_dir,
            token=token,
        )

    tokenizer = AutoTokenizer.from_pretrained(local_path, trust_remote_code=True)
    dtype = torch.float32
    device_map = None
    if torch.cuda.is_available():
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        device_map = "auto"

    model = AutoModelForCausalLM.from_pretrained(
        local_path,
        trust_remote_code=True,
        dtype=dtype,
        device_map=device_map,
        low_cpu_mem_usage=True,
    )
    if torch.cuda.is_available() and device_map is None:
        model = model.to("cuda")
    model.eval()
    return tokenizer, model


def _build_hf_prompt(tokenizer, user_prompt):
    messages = [
        {"role": "system", "content": ACADEMIC_SYSTEM_MSG},
        {"role": "user", "content": user_prompt},
    ]
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        except Exception:
            pass
    return f"{ACADEMIC_SYSTEM_MSG}\n\n{user_prompt}\n"


def _generate_local_hf_text(model_name, content, max_new_tokens=8192):
    tokenizer, model = _load_local_hf_model(model_name)
    prompt = _build_hf_prompt(tokenizer, content)
    inputs = tokenizer(prompt, return_tensors="pt")

    try:
        target_device = model.device
    except Exception:
        target_device = next(model.parameters()).device
    inputs = {k: v.to(target_device) for k, v in inputs.items()}

    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.3,
            top_p=0.9,
            repetition_penalty=1.05,
            pad_token_id=tokenizer.eos_token_id or tokenizer.pad_token_id,
        )

    generated_ids = output_ids[0][inputs["input_ids"].shape[-1]:]
    return tokenizer.decode(generated_ids, skip_special_tokens=True).strip()


def script_gen(client, model, prompt_path, tex_dir, script_path, speech_length=3, slides_per_min=4, MAX_RETRY=5, paper_type="latex"):
    with open(prompt_path, 'r', encoding='utf-8') as f_prompt: templete_prompt = f_prompt.read()
    token_usage = {}
    root_dir = Path(tex_dir)
    all_relative_paths = [str(file.relative_to(root_dir)) for file in root_dir.rglob("*") if file.is_file()]

    if paper_type == "pdf":
        paper_content = find_md_content(tex_dir)
        content_label = "This is the markdown content for paper:"
    else:
        tex_list = find_all_tex_files(tex_dir)
        paper_content = '/n'.join(tex_list)
        content_label = "This is the latex code for paper:"

    print(f"\nNote: The maximum number of chapters is {slides_per_min*speech_length}.")
    main_inference_prompt = [templete_prompt,f"\nNote: The maximum number of chapters is {slides_per_min*speech_length}. The speech contains {130*speech_length} words."
                             f"{content_label}", paper_content,
            "The file pathes in the project are: \n{}".format(str(all_relative_paths))
        ]


    main_inference_prompt = "\n".join(map(str, main_inference_prompt))
    # user_msg = BaseMessage.make_user_message(role_name="User", content=main_inference_prompt)
    # response = safe_step(agent, user_msg)
    # token_usage["slide_gen"] = response.info['usage']
    # content = response.msgs[-1].content
    for attempt in range(MAX_RETRY):
        try:

            if _is_local_hf_qwen(model):
                content = _generate_local_hf_text(model, main_inference_prompt)
            else:
                content = client_generation(client, model, main_inference_prompt)
            # --- 1. 识别并截取从 '{' 开始的内容 ---
            start_index = content.find('{')

            if start_index == -1:
                continue
            else:
                # 只保留从第一个 '{' 到结尾的内容
                json_content = content[start_index:]

                # 修复非法转义序列，避免 json.loads 报 escape error
                # 先把所有 \\ 临时替换，处理单个 \ 的非法转义，再还原
                # 合法转义: \" \\ \/ \b \f \n \r \t \uXXXX
                def fix_escapes(s):
                    result = []
                    i = 0
                    while i < len(s):
                        if s[i] == '\\':
                            if i + 1 < len(s):
                                next_c = s[i+1]
                                if next_c in ('"', '\\', '/', 'b', 'f', 'n', 'r', 't'):
                                    result.append(s[i:i+2])
                                    i += 2
                                elif next_c == 'u' and i + 5 < len(s) and all(c in '0123456789abcdefABCDEF' for c in s[i+2:i+6]):
                                    result.append(s[i:i+6])
                                    i += 6
                                else:
                                    result.append('\\\\')
                                    i += 1
                            else:
                                result.append('\\\\')
                                i += 1
                        else:
                            result.append(s[i])
                            i += 1
                    return ''.join(result)
                json_content = fix_escapes(json_content)

                data = safe_json_loads(json_content)
                if data is None:
                    raise ValueError("Failed to parse JSON from model output.")
                if not isinstance(data, dict):
                    raise ValueError(
                        f"Model output parsed as {type(data).__name__}, expected dict "
                        "(likely truncated JSON — increase max_new_tokens)."
                    )

                with open(script_path, "w", encoding="utf-8") as f:
                    json.dump(data, f, ensure_ascii=False, indent=2)
                return
        except Exception as e:
            print(f"An error occurred: {e}")
            # 打印出错位置附近的内容，方便调试
            if 'json_content' in dir() or 'json_content' in locals():
                try:
                    import json as _json
                    _json.loads(json_content)
                except _json.JSONDecodeError as je:
                    err_pos = je.pos
                    print(f"  Context around error (pos {err_pos}): {repr(json_content[max(0,err_pos-20):err_pos+20])}")
                except:
                    pass
            