# Author: jingqiwu2020@163.com

import os
from collections import Counter
import numpy as np
import tempfile

from PIL import Image

import json
from rapidfuzz import fuzz
from time import sleep

from prompt import get_slide_generation_prompt, get_evaluate_slide_prompt, get_slide_revision_prompt
from src.banana_util import encode_image_to_base64, openai_judge, openai_think_agent, \
    save_base64_image, genai_image_generator, merge_slides, extract_image_groups_from_tex


def merge_images_horizontal(paths):
    """Merge a list of image paths side by side, return PIL Image."""
    imgs = []
    for p in paths:
        try:
            imgs.append(Image.open(p).convert("RGB"))
        except Exception:
            continue
    if not imgs:
        return None
    if len(imgs) == 1:
        return imgs[0]
    h = max(im.height for im in imgs)
    resized = [im.resize((int(im.width * h / im.height), h), Image.LANCZOS) for im in imgs]
    total_w = sum(im.width for im in resized)
    canvas = Image.new("RGB", (total_w, h), (255, 255, 255))
    x = 0
    for im in resized:
        canvas.paste(im, (x, 0))
        x += im.width
    return canvas


def merge_images_vertical(pil_images):
    """Stack PIL images vertically, return PIL Image."""
    if not pil_images:
        return None
    if len(pil_images) == 1:
        return pil_images[0]
    w = max(im.width for im in pil_images)
    resized = [im.resize((w, int(im.height * w / im.width)), Image.LANCZOS) for im in pil_images]
    total_h = sum(im.height for im in resized)
    canvas = Image.new("RGB", (w, total_h), (255, 255, 255))
    y = 0
    for im in resized:
        canvas.paste(im, (0, y))
        y += im.height
    return canvas


def tex_images_to_url_list(tex_path, max_images=3):
    """
    Extract images from tex grouped by line, merge same-line images horizontally.
    If resulting groups > max_images, merge excess groups vertically into one.
    Returns list of base64 data URLs.
    """
    import io, base64
    groups = extract_image_groups_from_tex(tex_path)
    merged_pil = []
    for group in groups:
        img = merge_images_horizontal(group)
        if img:
            merged_pil.append(img)

    # If too many, merge tail groups into one
    if len(merged_pil) > max_images:
        head = merged_pil[:max_images - 1]
        tail = merge_images_vertical(merged_pil[max_images - 1:])
        merged_pil = head + ([tail] if tail else [])

    urls = []
    for img in merged_pil:
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode()
        urls.append(f"data:image/png;base64,{b64}")
    return urls


def insert_table(table_data):
    rows = len(table_data)

    prompt = "\nTable:"
    for r in range(rows):
        prompt += f"\nRow:{r + 1}:" + " | ".join(str(cell) for cell in table_data[r])
    return prompt


STYLE_RULE_KEYWORDS = {
    "title", "header", "body", "bullet", "caption", "layout", "color", "font", "spacing",
    "margin", "container", "visual", "table", "equation", "slide", "text", "image",
    "alignment", "align", "hierarchy", "template", "readability", "whitespace"
}
STYLE_RULE_BLOCKLIST = {
    "gemini", "openai", "antigravity", "api", "model", "version", "switch", "software",
    "failed", "error", "preview", "pipeline", "system", "retry"
}
SEVERITY_PENALTY = {"critical": 0.35, "major": 0.15, "minor": 0.05}
TARGET_CONTENT_SCORE = 10.0
TARGET_STYLE_SCORE = 8.0
STYLE_SCORE_HISTORY_LIMIT = 8
STYLE_FEEDBACK_HISTORY_LIMIT = 6
STYLE_VERSION_HISTORY_LIMIT = 40
STYLE_UPDATE_COOLDOWN_ATTEMPTS = 3
DECISION_FEATURE_KEYS = [
    "recoverability",
    "content_strength",
    "style_strength",
    "content_gap",
    "style_gap",
    "layout_gap",
    "text_gap",
    "readability_gap",
    "template_gap",
]
DEFAULT_DECISION_POLICY = {
    "version": 2,
    "learning_rate": 0.08,
    "opposite_rate": 0.08,
    "max_abs_weight": 3.0,
    "refine": {
        "bias": 0.0,
        "recoverability": 0.0,
        "content_strength": 0.0,
        "style_strength": 0.0,
        "content_gap": 0.0,
        "style_gap": 0.0,
        "layout_gap": 0.0,
        "text_gap": 0.0,
        "readability_gap": 0.0,
        "template_gap": 0.0,
    },
    "regenerate": {
        "bias": 0.0,
        "recoverability": 0.0,
        "content_strength": 0.0,
        "style_strength": 0.0,
        "content_gap": 0.0,
        "style_gap": 0.0,
        "layout_gap": 0.0,
        "text_gap": 0.0,
        "readability_gap": 0.0,
        "template_gap": 0.0,
    },
}


def clamp_score(value, default=0.0):
    try:
        return max(0.0, min(10.0, float(value)))
    except (TypeError, ValueError):
        return default


def dedupe_texts(items, limit=None):
    results = []
    seen = set()
    for item in items or []:
        if item is None:
            continue
        text = str(item).strip()
        if not text:
            continue
        normalized = " ".join(text.lower().split())
        if normalized in seen:
            continue
        seen.add(normalized)
        results.append(text)
        if limit and len(results) >= limit:
            break
    return results


def sanitize_style_rules(style_text, fallback=""):
    rules = []
    for raw_line in str(style_text or "").splitlines():
        line = raw_line.strip().lstrip("-*0123456789. ").strip()
        if not line:
            continue
        lower = line.lower()
        if any(term in lower for term in STYLE_RULE_BLOCKLIST):
            continue
        if not any(keyword in lower for keyword in STYLE_RULE_KEYWORDS):
            continue
        if not line.endswith("."):
            line += "."
        rules.append(line)
    rules = dedupe_texts(rules, limit=8)
    if len(rules) < 2:
        return fallback.strip()
    return "\n".join(rules)


def merge_style_patch(current_style, style_patch):
    current_rules = dedupe_texts(str(current_style or "").splitlines(), limit=8)
    patch_rules = dedupe_texts(str(style_patch or "").splitlines(), limit=5)
    # Prioritize newly generated patch rules so style evolution can still happen
    # after the current style has already reached the 8-rule cap.
    merged = dedupe_texts(patch_rules + current_rules, limit=8)
    return "\n".join(merged).strip()


def extract_style_version_ids(style_info):
    version_ids = []
    if not isinstance(style_info, dict):
        return version_ids
    for key, value in style_info.items():
        if not isinstance(value, dict) or not isinstance(key, str) or not key.startswith("v"):
            continue
        try:
            version_ids.append(int(key[1:]))
        except ValueError:
            continue
    return sorted(set(version_ids))


def get_next_style_version_id(style_info):
    version_ids = extract_style_version_ids(style_info)
    return (max(version_ids) + 1) if version_ids else 0


def sanitize_score_history(scores, limit=STYLE_SCORE_HISTORY_LIMIT):
    cleaned_scores = []
    for score in scores or []:
        try:
            cleaned_scores.append(clamp_score(score))
        except (TypeError, ValueError):
            continue
    return cleaned_scores[-limit:]


def get_default_style_info():
    return {
        "current_style_id": 0,
        "v0": {
            "style": "",
            "scores": [],
        },
    }


def compact_style_info(style_info, keep_versions=STYLE_VERSION_HISTORY_LIMIT):
    if not isinstance(style_info, dict):
        return get_default_style_info()

    version_ids = extract_style_version_ids(style_info)
    if not version_ids:
        return get_default_style_info()

    try:
        current_style_id = int(style_info.get("current_style_id"))
    except (TypeError, ValueError):
        current_style_id = version_ids[-1]

    if current_style_id not in version_ids:
        current_style_id = version_ids[-1]

    keep_versions = max(2, int(keep_versions))
    mandatory_ids = {current_style_id}
    if 0 in version_ids:
        mandatory_ids.add(0)

    recent_ids = [version_id for version_id in version_ids if version_id not in mandatory_ids]
    keep_budget = max(0, keep_versions - len(mandatory_ids))
    kept_ids = mandatory_ids.union(recent_ids[-keep_budget:])

    compacted = {
        key: value
        for key, value in style_info.items()
        if not (isinstance(key, str) and key.startswith("v"))
    }
    compacted["current_style_id"] = current_style_id
    for version_id in sorted(kept_ids):
        compacted[f"v{version_id}"] = style_info[f"v{version_id}"]
    return compacted


def load_style_info(style_path):
    style_info = get_default_style_info()
    if os.path.exists(style_path):
        try:
            with open(style_path, "r", encoding="utf-8") as f:
                stored = json.load(f)
            if isinstance(stored, dict):
                style_info = stored
        except Exception:
            style_info = get_default_style_info()

    style_info = compact_style_info(style_info)
    version_ids = extract_style_version_ids(style_info)
    current_style_id = int(style_info.get("current_style_id", version_ids[-1]))
    current_key = f"v{current_style_id}"
    current_entry = style_info.setdefault(current_key, {"style": "", "scores": []})
    current_style = sanitize_style_rules(current_entry.get("style", ""), fallback="")
    current_scores = sanitize_score_history(current_entry.get("scores", []))
    current_entry["style"] = current_style
    current_entry["scores"] = current_scores
    return style_info, current_style_id, current_style, current_scores


def sync_style_scores(style_info, style_id, scores):
    style_key = f"v{style_id}"
    style_entry = style_info.setdefault(style_key, {"style": "", "scores": []})
    style_entry["scores"] = sanitize_score_history(scores)


def save_style_info(style_path, style_info):
    compacted = compact_style_info(style_info)
    directory = os.path.dirname(style_path) or "."
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=directory, delete=False) as tmp_file:
            json.dump(compacted, tmp_file, ensure_ascii=False, indent=2)
            tmp_path = tmp_file.name
        os.replace(tmp_path, style_path)
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)

    style_info.clear()
    style_info.update(compacted)


def average_scores(score_map, keys):
    values = [clamp_score(score_map.get(key), default=None) for key in keys]
    values = [value for value in values if value is not None]
    if not values:
        return 0.0
    return sum(values) / len(values)


def bounded_ratio(value, cap):
    if cap <= 0:
        return 0.0
    return max(0.0, min(1.0, float(value) / float(cap)))


def normalize_issues(raw_issues):
    normalized = []
    for issue in raw_issues or []:
        if not isinstance(issue, dict):
            continue
        category = str(issue.get("category") or issue.get("type") or "general").strip().lower().replace(" ", "_")
        severity = str(issue.get("severity") or "major").strip().lower()
        if severity not in SEVERITY_PENALTY:
            severity = "major"
        affects = str(issue.get("affects") or "").strip().lower()
        if affects not in {"content", "style", "both"}:
            affects = "style" if any(
                token in category for token in ("layout", "hierarchy", "template", "readability")
            ) else "content"
        evidence = str(issue.get("evidence") or issue.get("problem") or "").strip()
        fix = str(issue.get("fix") or issue.get("suggestion") or issue.get("instruction") or "").strip()
        normalized.append({
            "category": category,
            "severity": severity,
            "affects": affects,
            "evidence": evidence,
            "fix": fix,
        })
    return normalized[:8]


def extract_decision_features(content_score, style_score, detailed_scores, check_with_template):
    layout_score = detailed_scores.get("layout_structure")
    text_score = detailed_scores.get("text_accuracy")
    readability_score = detailed_scores.get("readability")
    template_score = detailed_scores.get("template_alignment")

    content_strength = clamp_score(content_score) / 10.0
    style_strength = clamp_score(style_score) / 10.0
    features = {
        "recoverability": min(content_strength, style_strength),
        "content_strength": content_strength,
        "style_strength": style_strength,
        "content_gap": 1.0 - content_strength,
        "style_gap": 1.0 - style_strength,
        "layout_gap": 1.0 - clamp_score(layout_score, default=style_score) / 10.0,
        "text_gap": 1.0 - clamp_score(text_score, default=content_score) / 10.0,
        "readability_gap": 1.0 - clamp_score(readability_score, default=style_score) / 10.0,
        "template_gap": 0.0 if not check_with_template else 1.0 - clamp_score(template_score, default=style_score) / 10.0,
    }
    for key in DECISION_FEATURE_KEYS:
        features.setdefault(key, 0.0)
    return features


def get_default_decision_policy():
    return json.loads(json.dumps(DEFAULT_DECISION_POLICY))


def load_decision_policy(policy_path):
    policy = get_default_decision_policy()
    if not os.path.exists(policy_path):
        return policy
    try:
        with open(policy_path, "r", encoding="utf-8") as f:
            stored = json.load(f)
    except Exception:
        return policy

    if isinstance(stored, dict):
        for meta_key in ("version", "learning_rate", "opposite_rate", "max_abs_weight"):
            if meta_key in stored:
                policy[meta_key] = stored[meta_key]
        for action in ("refine", "regenerate"):
            if isinstance(stored.get(action), dict):
                for key in ("bias", *DECISION_FEATURE_KEYS):
                    if key in stored[action]:
                        policy[action][key] = float(stored[action][key])
    return policy


def save_decision_policy(policy_path, policy):
    with open(policy_path, "w", encoding="utf-8") as f:
        json.dump(policy, f, ensure_ascii=False, indent=2)


def compute_action_score(weight_map, feature_map):
    score = float(weight_map.get("bias", 0.0))
    for key in DECISION_FEATURE_KEYS:
        score += float(weight_map.get(key, 0.0)) * float(feature_map.get(key, 0.0))
    return score


def choose_generation_action(judge_data, decision_policy):
    feature_map = judge_data["decision_features"]
    refine_score = compute_action_score(decision_policy["refine"], feature_map)
    regenerate_score = compute_action_score(decision_policy["regenerate"], feature_map)
    action = "refine" if refine_score >= regenerate_score else "regenerate"
    return {
        "action": action,
        "refine_score": round(refine_score, 4),
        "regenerate_score": round(regenerate_score, 4),
        "feature_map": {key: round(feature_map[key], 4) for key in DECISION_FEATURE_KEYS},
    }


def evaluate_decision_reward(_previous_judge, new_judge):
    content_reward = (clamp_score(new_judge.get("content_score")) - TARGET_CONTENT_SCORE) / 10.0
    style_reward = (clamp_score(new_judge.get("style_score")) - TARGET_STYLE_SCORE) / 10.0
    reward = (content_reward + style_reward) / 2.0
    return max(-1.0, min(1.0, reward))


def update_decision_policy(decision_policy, previous_judge, decision_info, new_judge):
    action = decision_info["action"]
    reward = evaluate_decision_reward(previous_judge, new_judge)
    learning_rate = float(decision_policy.get("learning_rate", 0.08))
    max_abs_weight = float(decision_policy.get("max_abs_weight", 3.0))
    features = previous_judge["decision_features"]

    for key in DECISION_FEATURE_KEYS:
        feature_value = float(features.get(key, 0.0))
        if feature_value == 0:
            continue
        decision_policy[action][key] = max(
            -max_abs_weight,
            min(max_abs_weight, float(decision_policy[action].get(key, 0.0)) + learning_rate * reward * feature_value),
        )

    decision_policy[action]["bias"] = max(
        -max_abs_weight,
        min(max_abs_weight, float(decision_policy[action].get("bias", 0.0)) + learning_rate * reward * 0.2),
    )
    return decision_policy, round(reward, 4)


def normalize_judge_response(response, has_material_images, check_with_template):
    response = response if isinstance(response, dict) else {}
    raw_scores = response.get("detailed_scores") or response.get("scores") or {}
    alias_map = {
        "content": "content_coverage",
        "content_fidelity": "content_coverage",
        "text": "text_accuracy",
        "text_rendering": "text_accuracy",
        "layout": "layout_structure",
        "hierarchy": "visual_hierarchy",
        "template": "template_alignment",
        "style": "template_alignment",
    }
    detailed_scores = {}
    if isinstance(raw_scores, dict):
        for key, value in raw_scores.items():
            normalized_key = alias_map.get(str(key).strip().lower(), str(key).strip().lower())
            detailed_scores[normalized_key] = clamp_score(value, default=None)

    top_level_content = clamp_score(response.get("content_score"), default=None)
    top_level_style = clamp_score(response.get("style_consistent_score"), default=None)

    if detailed_scores.get("content_coverage") is None and top_level_content is not None:
        detailed_scores["content_coverage"] = top_level_content
    if detailed_scores.get("text_accuracy") is None and top_level_content is not None:
        detailed_scores["text_accuracy"] = top_level_content
    if detailed_scores.get("layout_structure") is None and top_level_style is not None:
        detailed_scores["layout_structure"] = top_level_style
    if detailed_scores.get("visual_hierarchy") is None and top_level_style is not None:
        detailed_scores["visual_hierarchy"] = top_level_style
    if detailed_scores.get("readability") is None:
        detailed_scores["readability"] = top_level_style if top_level_style is not None else top_level_content or 0.0
    if check_with_template and detailed_scores.get("template_alignment") is None:
        detailed_scores["template_alignment"] = top_level_style if top_level_style is not None else 0.0

    content_score = average_scores(detailed_scores, ("content_coverage", "text_accuracy"))
    style_keys = ["layout_structure", "visual_hierarchy", "readability"]
    if check_with_template:
        style_keys.append("template_alignment")
    style_score = average_scores(detailed_scores, style_keys)

    issues = normalize_issues(response.get("issues"))

    revision_plan = response.get("revision_plan") if isinstance(response.get("revision_plan"), dict) else {}
    priority_actions = dedupe_texts(revision_plan.get("priority_actions"), limit=4)
    if not priority_actions:
        priority_actions = dedupe_texts([issue["fix"] for issue in issues if issue["fix"]], limit=4)
    instruction = str(response.get("instruction") or "").strip()
    if not priority_actions and instruction:
        priority_actions = [instruction]

    style_patch_hints = dedupe_texts(revision_plan.get("style_patch_hints"), limit=4)
    if not style_patch_hints:
        style_patch_hints = dedupe_texts(
            [issue["fix"] for issue in issues if issue["affects"] in {"style", "both"} and issue["fix"]],
            limit=4,
        )

    summary = str(response.get("summary") or instruction or "").strip()
    if not summary:
        summary = "No explicit summary returned by judge."

    decision_features = extract_decision_features(content_score, style_score, detailed_scores, check_with_template)

    return {
        "summary": summary,
        "instruction": instruction or (priority_actions[0] if priority_actions else "No changes required."),
        "issues": issues,
        "priority_actions": priority_actions,
        "style_patch_hints": style_patch_hints,
        "content_score": round(content_score, 2),
        "style_score": round(style_score, 2),
        "detailed_scores": detailed_scores,
        "decision_features": {key: round(value, 4) for key, value in decision_features.items()},
        "critical_issue_count": sum(1 for issue in issues if issue["severity"] == "critical"),
        "major_issue_count": sum(1 for issue in issues if issue["severity"] == "major"),
    }


def build_modification_note(judge_data):
    detailed_score_text = ", ".join(
        f"{key}={clamp_score(value):.2f}" for key, value in judge_data["detailed_scores"].items() if value is not None
    )
    lines = [
        f"Summary: {judge_data['summary']}",
        "Scores: content={content:.2f}, style={style:.2f}".format(
            content=judge_data["content_score"],
            style=judge_data["style_score"],
        ),
        f"Detailed scores: {detailed_score_text}",
        "Priority actions:",
    ]
    if judge_data.get("generation_action"):
        lines.append(f"Generation action: {judge_data['generation_action']}")
    if judge_data.get("decision_scores"):
        lines.append(
            "Decision scores: refine={refine:.4f}, regenerate={regenerate:.4f}, chosen={chosen}".format(
                refine=judge_data["decision_scores"]["refine_score"],
                regenerate=judge_data["decision_scores"]["regenerate_score"],
                chosen=judge_data["decision_scores"]["action"],
            )
        )
    if judge_data.get("decision_reward") is not None:
        lines.append(f"Decision reward: {judge_data['decision_reward']:.4f}")
    actions = judge_data["priority_actions"] or [judge_data["instruction"]]
    lines.extend(f"- {action}" for action in actions)
    if judge_data["issues"]:
        lines.append("Issues:")
        for issue in judge_data["issues"]:
            evidence = f" | evidence: {issue['evidence']}" if issue["evidence"] else ""
            lines.append(
                f"- [{issue['severity']}] {issue['category']} -> {issue['fix'] or judge_data['instruction']}{evidence}"
            )
    return "\n".join(lines)


def candidate_rank(candidate):
    judge = candidate["judge"]
    return (
        min(judge["content_score"], judge["style_score"]),
        (judge["content_score"] + judge["style_score"]) / 2.0,
        candidate["attempt"],
    )


def should_stop_early(judge_data):
    return (
        judge_data["content_score"] >= TARGET_CONTENT_SCORE
        and judge_data["style_score"] >= TARGET_STYLE_SCORE
    )


def build_slide_failure_modes(attempt_records, candidate):
    failure_modes = []
    if candidate is None:
        return failure_modes

    records_by_attempt = {record["attempt"]: record for record in attempt_records}
    parent_attempt = candidate.get("parent_attempt")
    while parent_attempt is not None:
        record = records_by_attempt.get(parent_attempt)
        if record is None:
            break
        for issue in record["judge"]["issues"]:
            if not issue["fix"]:
                continue
            failure_modes.append(
                f"{issue['category']} ({issue['severity']}): {issue['fix']}"
            )
        parent_attempt = record.get("parent_attempt")
    return dedupe_texts(failure_modes, limit=4)


def get_style_feedback_entry(slide_id, attempt, judge_data):
    style_issues = [issue for issue in judge_data["issues"] if issue["affects"] in {"style", "both"}]
    if judge_data["style_score"] >= 8.5 and not style_issues:
        return None
    return {
        "slide_id": slide_id,
        "attempt": attempt,
        "style_score": judge_data["style_score"],
        "summary": judge_data["summary"],
        "issues": style_issues,
        "style_patch_hints": judge_data["style_patch_hints"],
    }


def summarize_style_failures(style_feedback_buffer):
    recent_feedback = style_feedback_buffer[-4:]
    category_counter = Counter()
    observations = []
    patch_hints = []
    for item in recent_feedback:
        for issue in item["issues"]:
            category_counter[issue["category"]] += 1
        issue_text = "; ".join(
            dedupe_texts(
                [
                    f"{issue['category']} ({issue['severity']}): {issue['fix'] or issue['evidence']}"
                    for issue in item["issues"]
                ],
                limit=3,
            )
        ) or item["summary"]
        observations.append(
            f"slide {item['slide_id']} attempt {item['attempt']} | style_score={item['style_score']:.2f} | {issue_text}"
        )
        patch_hints.extend(item["style_patch_hints"])

    repeated_categories = ", ".join(
        f"{category} x{count}" for category, count in category_counter.most_common(3)
    ) or "general style drift"
    hint_text = "\n".join(f"- {hint}" for hint in dedupe_texts(patch_hints, limit=4))
    observation_text = "\n".join(f"- {line}" for line in observations)
    return (
        f"Repeated style failure categories: {repeated_categories}\n"
        f"Recent observations:\n{observation_text}\n"
        f"Candidate reusable style fixes:\n{hint_text or '- Tighten template rules only where repeated failures appear.'}"
    )


def should_update_style(style_scores, style_feedback_buffer, threshold):
    recent_scores = [clamp_score(score) for score in style_scores[-4:]]
    recent_feedback = style_feedback_buffer[-4:]
    if len(recent_scores) < 2 or not recent_feedback:
        return False
    trigger_threshold = min(max(float(threshold), 7.0), 9.0)
    avg_style_score = sum(recent_scores) / len(recent_scores)
    low_score_cutoff = max(6.5, trigger_threshold - 1.0)
    low_score_count = sum(1 for score in recent_scores if score <= low_score_cutoff)
    repeated_categories = Counter(
        issue["category"]
        for item in recent_feedback
        for issue in item["issues"]
    )
    severe_issue_count = sum(
        1
        for item in recent_feedback
        for issue in item["issues"]
        if issue["severity"] in {"major", "critical"}
    )
    return (
        low_score_count >= 2
        or (
            avg_style_score < trigger_threshold
            and (
                max(repeated_categories.values(), default=0) >= 2
                or severe_issue_count >= 2
            )
        )
    )


# =====================================================================
# Generate PPT from script.json
# =====================================================================
def generate_ppt(script_path, client, image_generate_model="google/gemini-3-pro-image-preview",
                 judge_model="google/gemini-3-flash-preview",
                 style_model="google/gemini-3-flash-preview", template_dir="templates/2",
                 save_dir='tmp', root="assets/demo/latex_proj",logo_dir='uni-logo', update_style_thres=8.5, MAX_RETRY=3,
                 use_style=True, slide_action="auto"):
    if slide_action not in {"auto", "refine", "regenerate"}:
        raise ValueError(f"Unsupported slide_action: {slide_action}")
    os.makedirs(save_dir, exist_ok=True)
    policy_path = os.path.join(template_dir, "revision_policy.json")
    style_path = os.path.join(template_dir, "style.json")
    decision_policy = load_decision_policy(policy_path)
    if slide_action == "auto" and not os.path.exists(policy_path):
        save_decision_policy(policy_path, decision_policy)
    template_base64_image = encode_image_to_base64(f"{template_dir}/template.pdf")
    template_image_url = f"data:image/png;base64,{template_base64_image}"
    title_template_base64_image = encode_image_to_base64(f"{template_dir}/title_template.pdf")
    title_template_image_url = f"data:image/png;base64,{title_template_base64_image}"

    if use_style:
        style_info, current_style_id, current_style, current_style_scores = load_style_info(style_path)
    else:
        style_info = None
        current_style_id = 0
        current_style = ""
        current_style_scores = []
    style_feedback_buffer = []
    style_attempt_index = 0
    last_style_update_attempt_index = -STYLE_UPDATE_COOLDOWN_ATTEMPTS

    with open(script_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    first_institution = data['institutions'][0]
    print(f'first institution: {first_institution}')

    logo_path = os.path.join(logo_dir, f"{first_institution}.png")
    if not os.path.exists(logo_path):
        candidates = [f[:-4] for f in os.listdir(logo_dir) if f.endswith('.png')]
        best_match = None
        best_score = 0
        for candidate in candidates:
            score = fuzz.partial_ratio(first_institution, candidate)
            if score > best_score:
                best_score = score
                best_match = candidate
        if best_match and best_score >= 90:
            logo_path = os.path.join(logo_dir, f"{best_match}.png")
            print(f'Fuzzy matched logo: {best_match} (score: {best_score})')
        else:
            logo_path = None
            print(f'Logo not found for: {first_institution}')
    for slide_id in range(len(data["sections"])):
        if os.path.exists(os.path.join(save_dir, "final_{}.png".format(slide_id))):
            print(f"Slide {slide_id} existed!")
            continue
        section = data["sections"][slide_id]

        title = section["chapter"]
        slide_desc = ""
        check_with_template = True  # check style consistent
        has_material_images = False
        has_table = False
        image_prompt_url_list = [template_image_url if slide_id > 0 else title_template_image_url]

        if slide_id == 0:
            current_template_url = title_template_image_url
            slide_desc += f"This is Title slide.\nTitle:{data['title']}\nAuthors:{data['authors']}\n" + \
            f"Institutions:{','.join(data['institutions'])}"
            check_with_template = False  # No need
        if slide_id > 0:
            current_template_url = template_image_url
            slide_desc += f"Title: {title}\n"
            slide_desc += f"Text caption:{section['visual_text']['caption']}\n"
            for bullet_id, bullet in enumerate(section['visual_text']['bullets']):
                slide_desc += f"\nText bullet{bullet_id + 1}:{bullet['content']}\n"

        visual = section["visual_elements"]

        # TABLE
        if "table" in visual and visual["table"] is not None and len(visual["table"]) > 0:
            has_table = True
            slide_desc += insert_table(visual["table"])
            slide_desc += f"\nTable caption: {visual['table_caption']}"

        # IMAGES
        if "image_path" in visual and len(visual["image_path"]) > 0:
            has_material_images = True

            for img_path in visual["image_path"]:
                full_img_path = os.path.join(root, img_path)
                if not os.path.exists(full_img_path):
                    print(f"⚠️ Image not found, skipping: {full_img_path}")
                    continue
                if img_path.endswith(".tex"):
                    urls = tex_images_to_url_list(full_img_path, max_images=3)
                    image_prompt_url_list.extend(urls)
                else:
                    valid_img_exts = ('.png', '.jpg', '.jpeg', '.gif', '.bmp', '.tiff', '.tif', '.svg', '.webp')
                    if not full_img_path.lower().endswith(valid_img_exts):
                        continue
                    base64_image = encode_image_to_base64(full_img_path)
                    data_url = f"data:image/png;base64,{base64_image}"
                    image_prompt_url_list.append(data_url)

        # Equations
        if "equation" in visual and len(visual["equation"]) > 0:
            for equ_id, equation in enumerate(visual["equation"]):
                slide_desc += f"\nEquation{equ_id + 1}:{equation}"

        check_prompt = get_evaluate_slide_prompt(slide_desc, has_material_images, check_with_template)
        attempt_records = []

        for attempt in range(MAX_RETRY):
            best_candidate = max(attempt_records, key=candidate_rank) if attempt_records else None
            if best_candidate is None:
                decision_info = None
                generation_action = "seed"
            else:
                decision_info = choose_generation_action(best_candidate["judge"], decision_policy)
                if slide_action != "auto":
                    decision_info["action"] = slide_action
                generation_action = decision_info["action"]

            try:
                if generation_action == "refine":
                    best_judge = best_candidate["judge"]
                    prompt = get_slide_revision_prompt(
                        slide_desc,
                        qa_summary=best_judge["summary"],
                        priority_actions=best_judge["priority_actions"],
                        key_principles=current_style,
                        language="en",
                        has_material_images=has_material_images,
                        failure_modes=build_slide_failure_modes(attempt_records, best_candidate),
                    )
                    revision_inputs = [best_candidate["image_url"], current_template_url] + image_prompt_url_list[1:]
                    image_url = genai_image_generator(
                        client.base_url,
                        client.api_key,
                        image_generate_model,
                        prompt,
                        revision_inputs,
                        MAX_RETRY=3,
                    )
                else:
                    prompt = get_slide_generation_prompt(slide_desc,
                                                         has_material_images=has_material_images,
                                                         has_table=has_table,
                                                         key_principles=current_style,
                                                         language="en")

                    image_url = genai_image_generator(
                        client.base_url,
                        client.api_key,
                        image_generate_model,
                        prompt,
                        image_prompt_url_list,
                        MAX_RETRY=3,
                    )
            except RuntimeError as exc:
                if attempt_records:
                    print(f"Slide {slide_id} image generation failed on attempt {attempt + 1}; using best existing candidate. {exc}")
                    break
                raise

            response = openai_judge(
                client, judge_model, image_url, check_prompt, image_prompt_url_list, check_with_template
            )
            judge_data = normalize_judge_response(response, has_material_images, check_with_template)
            judge_data["generation_action"] = generation_action
            if decision_info is not None:
                judge_data["decision_scores"] = {
                    "action": decision_info["action"],
                    "refine_score": decision_info["refine_score"],
                    "regenerate_score": decision_info["regenerate_score"],
                }
                if slide_action == "auto":
                    decision_policy, reward = update_decision_policy(
                        decision_policy, best_candidate["judge"], decision_info, judge_data
                    )
                    judge_data["decision_reward"] = reward
            attempt_records.append({
                "attempt": attempt + 1,
                "image_url": image_url,
                "judge": judge_data,
                "parent_attempt": best_candidate["attempt"] if best_candidate else None,
                "generation_action": generation_action,
            })

            if use_style:
                style_attempt_index += 1
                current_style_scores.append(judge_data["style_score"])
                current_style_scores = current_style_scores[-STYLE_SCORE_HISTORY_LIMIT:]
                sync_style_scores(style_info, current_style_id, current_style_scores)
                style_feedback = get_style_feedback_entry(slide_id, attempt + 1, judge_data)
                if style_feedback is not None:
                    style_feedback_buffer.append(style_feedback)
                    style_feedback_buffer = style_feedback_buffer[-STYLE_FEEDBACK_HISTORY_LIMIT:]
                cooldown_satisfied = (
                    style_attempt_index - last_style_update_attempt_index >= STYLE_UPDATE_COOLDOWN_ATTEMPTS
                )
                if (
                    slide_id > 0
                    and cooldown_satisfied
                    and should_update_style(current_style_scores, style_feedback_buffer, update_style_thres)
                ):
                    feedback_summary = summarize_style_failures(style_feedback_buffer)
                    style_patch = openai_think_agent(
                        client,
                        style_model,
                        current_template_url,
                        image_url,
                        current_style,
                        feedback_summary,
                    )
                    sanitized_patch = sanitize_style_rules(style_patch, fallback="")
                    merged_style = merge_style_patch(current_style, sanitized_patch)
                    if merged_style and merged_style != current_style:
                        previous_style_id = current_style_id
                        sync_style_scores(style_info, previous_style_id, current_style_scores)
                        current_style = merged_style
                        current_style_id = get_next_style_version_id(style_info)
                        style_info["current_style_id"] = current_style_id
                        current_style_scores = []
                        last_style_update_attempt_index = style_attempt_index
                        style_feedback_buffer = []
                        style_info[f"v{current_style_id}"] = {
                            "style": current_style,
                            "scores": current_style_scores,
                            "parent_style_id": previous_style_id,
                            "style_patch": sanitized_patch,
                            "trigger_feedback": feedback_summary,
                            "trigger_slide_id": slide_id,
                            "trigger_attempt": attempt + 1,
                        }
                        save_style_info(style_path, style_info)
                        print(f"Update style...Current style id: {current_style_id}")
                        print(f"Style patch:\n{sanitized_patch}")

            save_base64_image(image_url, os.path.join(save_dir,
                                                      f"{slide_id}_{attempt + 1}_score{judge_data['style_score']}_{judge_data['content_score']}.png"))
            with open(os.path.join(save_dir, f"modification_{slide_id}_{attempt + 1}_{generation_action}.txt"), 'w',
                      encoding='utf-8') as f:
                f.write(build_modification_note(judge_data))
            with open(os.path.join(save_dir, f"evaluation_{slide_id}_{attempt + 1}.json"), 'w', encoding='utf-8') as f:
                json.dump(judge_data, f, ensure_ascii=False, indent=2)
            if should_stop_early(judge_data):
                break
            print(f"Slide {slide_id} still below target quality. Retry {attempt + 1}/{MAX_RETRY}...")

        best_candidate = max(attempt_records, key=candidate_rank)

        final_path = os.path.join(save_dir, "final_{}.png".format(slide_id))
        save_base64_image(best_candidate["image_url"], final_path)
        sleep(1)
        if logo_path:
            logo_img = Image.open(logo_path).convert("RGBA")
            slide_img = Image.open(final_path).convert("RGBA")
            if logo_img.width /logo_img.height < 1.5:
                logo_h = int(slide_img.height * 0.1)
                logo_w = int(logo_img.width * logo_h / logo_img.height)
            else:
                logo_w = int(slide_img.width * 0.15)
                logo_h = int(logo_img.height * logo_w / logo_img.width)
            logo_img = logo_img.resize((logo_w, logo_h), Image.LANCZOS)

            # Create white background with padding
            padding = int(min(logo_w, logo_h) * 0.1)
            bg_w = logo_w + 2 * padding
            bg_h = logo_h + 2 * padding
            white_bg = Image.new("RGBA", (bg_w, bg_h), (255, 255, 255, 255))
            white_bg.paste(logo_img, (padding, padding), logo_img)

            # Position in top-right corner
            margin = 0
            x = slide_img.width - bg_w - margin
            y = margin
            slide_img.paste(white_bg, (x, y), white_bg)
            if os.path.exists(final_path):
                os.remove(final_path)
            slide_img.convert("RGB").save(final_path)

    if use_style:
        sync_style_scores(style_info, current_style_id, current_style_scores)
        save_style_info(style_path, style_info)
    if slide_action == "auto":
        save_decision_policy(policy_path, decision_policy)

    # Merge all final slide images into a single PDF
    num_slides = len(data["sections"])
    slide_images = []
    for slide_id in range(num_slides):
        img_path = os.path.join(save_dir, f"final_{slide_id}.png")
        if os.path.exists(img_path):
            slide_images.append(img_path)
    merge_slides(save_dir, slide_images)
