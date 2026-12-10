# Author: jingqiwu2020@163.com
import base64

import json
import os
import platform
import re

import time

import requests
from google.genai import types

from PIL import Image

from pdf2image import convert_from_path
import img2pdf
def merge_slides(save_dir,slide_image_paths):

    pdf_path = os.path.join(save_dir, "slides.pdf")
    with open(pdf_path, "wb") as f:
        f.write(img2pdf.convert(slide_image_paths))
    print(f"Slides PDF saved to {pdf_path}")
ACADEMIC_SYSTEM_MSG = (
    "You are an AI assistant for academic presentation generation. "
    "All tasks involve processing research paper content to create educational slides. "
    "Content is strictly for academic and research purposes."
)


def _looks_like_html(text):
    stripped = text.lstrip().lower()
    return stripped.startswith("<!doctype html") or stripped.startswith("<html")


def _content_to_text(content):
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


def _extract_text_from_sse(data_string):
    if not isinstance(data_string, str):
        return None
    lines = data_string.strip().split("\n")
    text = ""
    for line in lines:
        if not line.startswith("data: "):
            continue
        json_str = line[6:]
        try:
            data = json.loads(json_str)
            if (
                data.get("choices")
                and len(data["choices"]) > 0
                and data["choices"][0].get("delta")
                and data["choices"][0]["delta"].get("content")
            ):
                text += data["choices"][0]["delta"]["content"]
        except json.JSONDecodeError:
            pass
        except Exception as e:
            print(f"Error processing data: {e}")
    return text or None


def _response_to_text(response):
    if isinstance(response, str):
        if _looks_like_html(response):
            raise ValueError("Provider returned HTML instead of a chat completion.")
        return _extract_text_from_sse(response) or response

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


def client_generation(client, model, content, max_retry=1, system_message=None):
    if system_message is None:
        system_message = ACADEMIC_SYSTEM_MSG
    messages = [
        {"role": "system", "content": system_message},
        {"role": "user", "content": content},
    ]
    for attempt in range(max_retry):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=0.3,
            )
            result = _response_to_text(response)
            if result:
                return result
        except Exception:
            time.sleep(1)

    raise RuntimeError(f"{model} failed after maximum retries.")


def pdf_convert_from_path(img_path, dpi=200,
                          poppler_path=r'C:\Program Files\poppler-25.12.0\Library\bin'):
    sys = platform.system()
    if sys == "Windows":
        return convert_from_path(img_path, dpi=dpi,
                                 poppler_path=poppler_path)
    return convert_from_path(img_path, dpi=dpi, )


def load_paper_image(image_path, dpi=200):
    if image_path.endswith(".pdf"):
        png_path = image_path[:-4] + ".png"

        if not os.path.exists(png_path):
            image = pdf_convert_from_path(image_path, dpi=dpi)[0]

            image.save(png_path)
            return image
        image_path = png_path
    return Image.open(image_path)


def encode_image_to_base64(image_path):
    if image_path.endswith(".pdf"):
        png_path = image_path[:-4] + ".png"

        if not os.path.exists(png_path):
            image = pdf_convert_from_path(image_path, dpi=200)[0]

            image.save(png_path)
        image_path = png_path
    elif image_path.endswith(".svg"):
        import cairosvg
        png_path = image_path[:-4] + ".png"
        if not os.path.exists(png_path):
            cairosvg.svg2png(url=image_path, write_to=png_path)
        image_path = png_path
    elif not image_path.endswith(".png"):
        img = Image.open(image_path)
        image_path = image_path[:-4] + ".png"
        img.save(image_path, format="PNG")

    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')


def save_base64_image(data_url, output_path):
    # data_url format: "data:image/png;base64,AAAA..."
    if ',' in data_url:
        header, encoded = data_url.split(",", 1)
    else:
        encoded = data_url
    image_bytes = base64.b64decode(encoded)

    with open(output_path, "wb") as f:
        f.write(image_bytes)

    print("Saved:", output_path)


def download_encode_image(image_url):
    response = requests.get(image_url)
    response.raise_for_status()

    # Convert binary to base64
    base64_str = base64.b64encode(response.content).decode("utf-8")

    return base64_str


def extract_from_stream(data_string):
    """
    Extract content from SSE stream data

    Args:
        data_string: The raw SSE data string
    """
    text = _extract_text_from_sse(data_string)
    if text is not None:
        return text
    print("No valid image data found in the stream")
    return None


def openai_image_generator(client, model, content_parts, image_config, MAX_RETRY=5):
    for attempt in range(MAX_RETRY):
        try:
            # Request image generation

            result = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": content_parts}],
                extra_body={
                    "modalities": ["image"],
                    "image_config": image_config,
                },
            )

            image_url = extract_from_stream(result)
            if image_url:
                return image_url.split('(')[1].replace(')', '')  # images_b64[0]

            print(f"Image not generated. {result} Retry {attempt + 1}/{MAX_RETRY}...")

        except Exception as e:
            # Catch API / network / runtime errors
            print(f"Error during image generation (attempt {attempt + 1}/{MAX_RETRY}): {e}")
        time.sleep(1)

    raise RuntimeError("Failed to generate image after multiple retries.")


def genai_image_generator(url, api_key, model, text_prompt, image_urls, size="16:9", resolution="1K", MAX_RETRY=5):
    # model can be a single string or a list of strings (fallback order)
    model_list = model if isinstance(model, list) else [model]

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }

    for current_model in model_list:
        for attempt in range(MAX_RETRY):
            payload = {
                "model": current_model,
                "prompt": text_prompt,
                "size": size,
                "n": 1,
                "resolution": resolution,
                "image_urls": image_urls,
                "temperature": 0.5
            }

            response = requests.post(f'{url}images/generations', json=payload, headers=headers)

            if response.status_code == 200:
                result = response.json()
                task_id = result["data"][0]["task_id"]

                task_failed = False
                while True:
                    response = requests.get(f'{url}tasks/{task_id}', headers=headers)
                    result = response.json()
                    status = result.get("data", {}).get("status")

                    if status == "completed":
                        image_url = result["data"]["result"]["images"][0]["url"][0]
                        image_url = image_url.split(',')[0]
                        return "data:image/png;base64," + download_encode_image(image_url)

                    elif status == "failed":
                        print(f"Task failed for model '{current_model}' (attempt {attempt + 1}/{MAX_RETRY})")
                        task_failed = True
                        break

                    time.sleep(3)

                if task_failed:
                    break  # stop retrying this model, try next

            else:
                print(f"Model '{current_model}' attempt {attempt + 1}: {response.status_code} {response.text}")

            time.sleep(2)

        print(f"Model '{current_model}' exhausted all retries, trying next model...")

    raise RuntimeError("Image generation failed after trying all models.")


def openai_judge(client, model, image_url, check_prompt, image_prompt_url_list, check_with_template, MAX_RETRY=3):
    # Only send template (index 0) + generated slide - do NOT send material images
    # to avoid triggering content filters with too many images.
    check_content_parts = []
    if check_with_template:
        check_content_parts.extend([
            {
                "type": "text",
                "text": "Please use the following image as the reference template."
            },
            {
                "type": "image_url",
                "image_url": {
                    "url": image_prompt_url_list[0]
                }
            }
        ])

    check_content_parts.extend([
        {
            "type": "text",
            "text": "\n\nThe following image is the slide to be evaluated."
        },
        {
            "type": "image_url",
            "image_url": {
                "url": image_url
            }
        },
        {
            "type": "text",
            "text": f"\n\n{check_prompt}"
        }
    ])
    for attempt in range(MAX_RETRY):
        try:
            content = client_generation(client, model, check_content_parts)
            data = safe_json_loads(content)
            if data is not None:
                return data
        except Exception as e:
            print(f"An error occurred: {e}, Retry...")
        # finally:
        #     # 4. 无论是否成功读取，都删除该临时文件
        #     if os.path.exists(temp_filename):
        #         os.remove(temp_filename)
        #         # print(f"已清理临时文件: {temp_filename}")
        # 

def genai_judge(client, model, image_url, check_prompt, image_content_parts, check_with_template, MAX_RETRY=5):
    check_content_parts = [check_prompt, "\n\nThe following image is the slide to be evaluated.", image_url]

    if check_with_template:
        # Append template + target slide context
        check_content_parts.extend(image_content_parts[:1])
    # else:
    # Append only the target slide context (exclude template)
    # check_content_parts.extend(image_content_parts[2:])

    for attempt in range(MAX_RETRY):
        try:

            response = client.models.generate_content(
                model=model,
                contents=check_content_parts,
                config=types.GenerateContentConfig()
            )
            # 提取文本内容
            if response.text:

                ans_text = response.text
                ans_json = safe_json_loads(ans_text)

                if ans_json is not None:
                    return ans_json
                else:
                    print(f"Invalid JSON output. Retry {attempt + 1}/{MAX_RETRY}...")
                    print("Raw output:", repr(ans_text))

            else:
                print(f"{response.text}. Answer not generated. Retry {attempt + 1}/{MAX_RETRY}...")
        except Exception as e:
            # Catch API / network / runtime errors
            print(f"Answer not generated. Retry {attempt + 1}/{MAX_RETRY}...")
        time.sleep(1)

    raise RuntimeError("Failed to generate valid JSON after multiple retries.")


def ai_slides_style_analyze(client, model, slidelist, MAX_RETRY=5):
    content_parts = [{
        "type": "text",
        "text": (
            "You are an expert Presentation Quality Assurance (QA) analyst.\n"
            "Task: Identify and summarize the visual and structural style exhibited by the provided slides.\n"
            "Focus on layout consistency, typography, color scheme, visual hierarchy, and spacing.\n"
            "Output: 3–5 concise instructions. Do not include explanations or commentary."
        )
    }]

    for data_url in slidelist:
        content_parts.append({
            "type": "image_url",
            "image_url": {
                "url": data_url
            }})
    for attempt in range(MAX_RETRY):
        try:
            # Request image generation
            result = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": content_parts}],
            )

            # Validate response
            if result.choices and len(result.choices) > 0:
                message = result.choices[0].message.content

                return message

            print(f"Key design principle not generated. Retry {attempt + 1}/{MAX_RETRY}...")

        except Exception as e:
            # Catch API / network / runtime errors
            print(f"Key design principle not generated. Retry {attempt + 1}/{MAX_RETRY}...")

        time.sleep(1)

    raise RuntimeError("Failed to generate key design principle after multiple retries.")


def openai_think_agent(
        client,
        model,
        template_url: str,
        low_quality_slide_url: str,
        current_style: str,
        qa_reason: str,
        max_retry: int = 5,
):
    """
    Think Agent for online style self-calibration.

    Given a template, a low-quality slide, the current style descriptor,
    and aggregated QA feedback, produce a minimal, generalized style patch
    to improve future template consistency.

    Returns:
        A reusable style patch, not slide-specific edits.
    """

    prompt_text = f"""
Context: This is part of an academic paper-to-presentation pipeline. \
All content relates to research paper slides.

Role:
You are a Style Adaptation Agent for academic presentation generation.

Task:
Based on the provided template, a low-quality slide, and the QA feedback,
identify deficiencies in the CURRENT STYLE DESCRIPTION and propose minimal,
generalizable updates to improve future template consistency.

Strict Constraints:
- Changes must generalize beyond this single slide.
- Prefer tightening or clarifying constraints over adding new ones.
- Only mention visible presentation style rules: layout, spacing, alignment,
  typography, color behavior, hierarchy, caption placement, bullet formatting,
  table treatment, equation placement, or image containment.
- Do NOT mention models, APIs, software, versions, system errors, or pipeline internals.
- Do NOT mention topic-specific content from this paper or this slide.
- If the feedback is noisy, extract only the repeated style failure pattern.

Current Style Descriptor:
<current_style>
{current_style}
</current_style>

QA Feedback:
<qa_feedback>
{qa_reason}
</qa_feedback>

Output Requirements (STRICT):
- Output ONLY text.
- Output exactly 3-5 concise style refinement lines.
- Each line must be a reusable style rule, not an explanation.
- Each line must be actionable and self-contained.
- No commentary, no numbering, no headings.

The following image is the TEMPLATE (style reference):
"""

    content = [
        {"type": "text", "text": prompt_text},
        {
            "type": "image_url",
            "image_url": {"url": template_url},
        },
        {"type": "text", "text": "The following image is the slide to improve:\n"},
        {
            "type": "image_url",
            "image_url": {"url": low_quality_slide_url},
        },
    ]
    return client_generation(client, model, content, max_retry=max_retry)
    # for attempt in range(max_retry):
    #     try:
    #         response = client.chat.completions.create(
    #             model=model,
    #             messages=[{"role": "user", "content": content}],
    #         )
    #         content = extract_from_stream(response)
    #         if content:
    #             return content
    #
    #     except Exception:
    #         time.sleep(1)
    #
    # raise RuntimeError("Style adaptation failed after maximum retries.")


def genai_think_agent(
        client,
        model,
        template: str,
        low_quality_slide: str,
        current_style: str,
        qa_reason: str,
        max_retry: int = 5,
):
    """
    Think Agent for online style self-calibration.

    Given a template, a low-quality slide, the current style descriptor,
    and QA failure reason, produce a minimal, generalized style patch
    to improve future template consistency.

    Returns:
        A structured style update (patch-level), NOT slide-specific edits.
    """

    prompt_text = f"""
Role:
You are a reflective Style Adaptation Agent bound to a fixed presentation template.

Task:
Based on the provided template, a low-quality slide, and the QA failure reason,
identify deficiencies in the CURRENT STYLE DESCRIPTION and propose minimal,
generalizable updates to improve future template consistency.

Strict Constraints:
- Changes must generalize beyond this single slide.
- Prefer tightening or clarifying constraints over adding new ones.

Current Style Descriptor:
<current_style>
{current_style}
</current_style>

QA Failure Reason:
<qa_reason>
{qa_reason}
</qa_reason>

Output Requirements (STRICT):
- Output ONLY text.
- Output exactly 3–5 concise style refinement lines.
- Each line must be a reusable style rule, not an explanation.
- No commentary, no numbering, no headings.

The following image is the TEMPLATE (style reference):
"""

    content = [prompt_text, template, "The following image is the low quality slide:\n", low_quality_slide]

    for attempt in range(max_retry):
        try:
            response = client.models.generate_content(
                model=model,
                contents=content,
                config=types.GenerateContentConfig()
            )
            # 提取文本内容
            if response.text:
                return response.text

        except Exception:
            time.sleep(1)

    raise RuntimeError("Style adaptation failed after maximum retries.")


def extract_image_paths_from_tex(tex_path):
    """
    Extract image file paths from a .tex file.
    Looks for \\includegraphics[...]{path} patterns.

    Returns a list of image paths (relative to the tex file's directory).
    """
    import re
    tex_dir = os.path.dirname(tex_path)
    with open(tex_path, "r", encoding="utf-8", errors="ignore") as f:
        content = f.read()

    # Remove commented lines before extracting image paths
    lines = content.splitlines()
    lines = [line for line in lines if not line.lstrip().startswith('%')]
    content = '\n'.join(lines)

    pattern = r'\\includegraphics(?:\[.*?\])?\{([^}]+)\}'
    matches = re.findall(pattern, content)

    def resolve_path(img_path):
        if os.path.isabs(img_path):
            return img_path
        exts = [""] + [".png", ".jpg", ".jpeg", ".pdf", ".eps", ".svg"]
        # Search from tex_dir upward to avoid repeated dir segments
        search_dirs = []
        d = tex_dir
        for _ in range(4):
            search_dirs.append(d)
            parent = os.path.dirname(d)
            if parent == d:
                break
            d = parent
        for search_dir in search_dirs:
            for ext in exts:
                candidate = os.path.normpath(os.path.join(search_dir, img_path + ext))
                if os.path.exists(candidate):
                    return candidate
        return None

    image_paths = []
    for match in matches:
        resolved = resolve_path(match.strip())
        if resolved is not None:
            image_paths.append(resolved)

    return image_paths


def extract_image_groups_from_tex(tex_path):
    """
    Extract image paths from a .tex file, grouped by source line.
    Images on the same line are in the same group (to be merged horizontally).
    Returns List[List[str]] - each inner list is one row of images.
    """
    import re
    tex_dir = os.path.dirname(tex_path)
    with open(tex_path, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()

    def resolve_path(img_path):
        if os.path.isabs(img_path):
            return img_path
        exts = [""] + [".png", ".jpg", ".jpeg", ".pdf", ".eps", ".svg"]
        search_dirs = []
        d = tex_dir
        for _ in range(4):
            search_dirs.append(d)
            parent = os.path.dirname(d)
            if parent == d:
                break
            d = parent
        for search_dir in search_dirs:
            for ext in exts:
                candidate = os.path.normpath(os.path.join(search_dir, img_path + ext))
                if os.path.exists(candidate):
                    return candidate
        return None

    pattern = r'\\includegraphics(?:\[.*?\])?\{([^}]+)\}'
    groups = []
    for line in lines:
        if line.lstrip().startswith('%'):
            continue
        matches = re.findall(pattern, line)
        if not matches:
            continue
        row = []
        for m in matches:
            resolved = resolve_path(m.strip())
            if resolved:
                row.append(resolved)
        if row:
            groups.append(row)
    return groups


def safe_json_loads(text):
    if not text or not text.strip():
        return None

    def _strip_code_fence(payload):
        payload = payload.strip()
        if not payload.startswith("```"):
            return payload
        lines = payload.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        payload = "\n".join(lines).strip()
        if payload.lower().startswith("json"):
            payload = payload[4:].strip()
        return payload

    def _remove_trailing_commas(payload):
        return re.sub(r",(\s*[}\]])", r"\1", payload)

    text = _strip_code_fence(text)

    for candidate in (text, _remove_trailing_commas(text)):
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass

    match = re.search(r"(\{.*\}|\[.*\])", text, re.DOTALL)
    candidates = []
    if match:
        candidates.append(match.group(1))

    start_positions = [idx for idx, char in enumerate(text) if char in "[{"]
    decoder = json.JSONDecoder()
    for start in start_positions[:5]:
        snippet = text[start:]
        candidates.append(snippet)
        candidates.append(_remove_trailing_commas(snippet))
        for candidate in candidates[-2:]:
            try:
                parsed, _ = decoder.raw_decode(candidate)
                return parsed
            except json.JSONDecodeError:
                continue

    for candidate in candidates:
        try:
            return json.loads(_remove_trailing_commas(candidate))
        except json.JSONDecodeError:
            continue
    return None
