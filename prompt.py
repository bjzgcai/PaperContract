# Author: jingqiwu2020@163.com
import logging

logger = logging.getLogger(__name__)

# 语言配置映射
LANGUAGE_CONFIG = {
    'zh': {
        'name': '中文',
        'instruction': '请使用全中文输出。',
        'ppt_text': 'PPT文字请使用全中文。'
    },
    'ja': {
        'name': '日本語',
        'instruction': 'すべて日本語で出力してください。',
        'ppt_text': 'PPTのテキストは全て日本語で出力してください。'
    },
    'en': {
        'name': 'English',
        'instruction': 'Please output all in English.',
        'ppt_text': 'Use English for PPT text.'
    },
    'auto': {
        'name': '自动',
        'instruction': '',  # 自动模式不添加语言限制
        'ppt_text': ''
    }
}



def get_language_instruction(language: str = None) -> str:
    """
    获取语言限制指令文本

    """
    config = LANGUAGE_CONFIG.get(language, LANGUAGE_CONFIG['en'])
    return config['instruction']


def get_slide_generation_prompt(
    slide_desc: str,
    has_material_images: bool = False,
    has_table: bool = False,
    key_principles: str | None = None,
    language: str | None = None,
) -> str:
    """
    Generate a prompt for high-quality academic slide image generation.

    Args:
        slide_desc: Natural language description of the target slide.
        has_material_images: Whether external material images are provided and must be included.
        has_table: Whether the slide contains a table that should be rendered explicitly.
        key_principles: Optional additional design or methodological constraints.
        language: Optional language constraint for generated text.

    Returns:
        A formatted prompt string for slide generation.
    """

    # ---- Base role definition ----
    role_definition = (
        "You are a professional UI/UX presentation designer specializing in the creation "
        "of a wide-angle 16:9 high-quality slide for academic presentation."
    )

    # ---- Design guidelines ----
    design_guidelines = [

        "Text must be free of typographical errors and readable at a glance.",
        "Extract the visual theme from Image 1—including the primary/secondary color palette, font styles, ",
        "and whitespace distribution. Apply this design system to new content, ensuring the layout remains minimalist and professional without duplicating any text or figures from the original."
        "However, treat the first image as a reference only—do not replicate its specific content or assets.",
        "Render all text from the slide description completely and accurately, "
        "with no omission, redundancy, or hallucinated content.",
        "Automatically design an optimal layout and composition based on the content.",
        "Design appropriately sized explanatory annotations, graphics, or illustrations where helpful."
    ]

    # ---- Optional constraints ----
    optional_sections = []

    language_instruction = get_language_instruction(language)
    if language_instruction:
        optional_sections.append(language_instruction.strip())

    if has_material_images:
        optional_sections.append(
            "Other provided material images must be included exactly as-is. Do not crop, distort, restyle, or replace them."
        )
    elif not has_table:
        optional_sections.append(
            "No external material images are provided. "
            "You MUST enrich the slide by designing and placing 1-2 appropriate visual elements "
            "(e.g., diagrams, flowcharts, icons, illustrations, or conceptual figures) "
            "that directly support the slide content. "
            "These visuals should be original, content-relevant, and seamlessly integrated into the layout."
        )

    if has_table:
        optional_sections.append(
            "This slide includes a table. Render it as an explicit, readable table with the described rows and values preserved accurately."
        )

    # ---- Prompt assembly ----
    prompt = f"""\
Context: You are generating a slide for an academic research paper presentation.
{role_definition}

The following is the academic slide content to visualize:
<slide_description>
{slide_desc}
</slide_description>

<design_guidelines>
{chr(10).join(f"* {g}" for g in design_guidelines)}
</design_guidelines>

<design_style>
{key_principles}
</design_style>

{chr(10).join(optional_sections)}
"""

    logger.debug(f"[get_slide_generation_prompt] Final prompt:\n{prompt}")
    return prompt

def get_slide_revision_prompt(
    slide_desc: str,
    qa_summary: str,
    priority_actions: list[str] | None = None,
    key_principles: str | None = None,
    language: str | None = None,
    has_material_images: bool = False,
    failure_modes: list[str] | None = None,
) -> str:
    """
    Generate a prompt for revising an existing slide draft.

    Image conventions expected by the caller:
    - Image 1: current best draft to revise
    - Image 2: template reference
    - Remaining images: required material figures/assets
    """

    language_instruction = get_language_instruction(language)
    actions = priority_actions or []
    failure_modes = failure_modes or []

    optional_sections = []
    if language_instruction:
        optional_sections.append(language_instruction.strip())
    if has_material_images:
        optional_sections.append(
            "All material images provided after the template must remain faithful to the source. "
            "Do not crop away key content, redraw them, or replace them with new illustrations."
        )
    if failure_modes:
        optional_sections.append(
            "Avoid repeating these failure patterns:\n" +
            "\n".join(f"* {item}" for item in failure_modes)
        )

    prompt = f"""\
Context: You are revising an academic presentation slide.
Role: You are a professional presentation designer performing a targeted correction pass.

Image semantics:
- Image 1 is the current draft that should be improved, not discarded blindly.
- Image 2 is the visual template that defines layout, typography, spacing, and color behavior.
- Any remaining images are required source materials.

Task:
- Preserve the parts of Image 1 that already work.
- Fix the QA issues listed below with minimal necessary changes.
- Keep the final slide 16:9, polished, readable, and faithful to the slide description.

The target slide content is:
<slide_description>
{slide_desc}
</slide_description>

Current design style rules:
<design_style>
{key_principles}
</design_style>

QA summary:
<qa_summary>
{qa_summary}
</qa_summary>

Priority fixes:
{chr(10).join(f"* {item}" for item in actions) if actions else "* Resolve the highest-priority QA issues without introducing new ones."}

Hard constraints:
* Keep all required text complete and accurate.
* Do not add unsupported claims, labels, or decorative text.
* Preserve the template's overall structure, alignment logic, whitespace rhythm, and visual hierarchy.
* Only make changes that directly address the listed QA issues.

{chr(10).join(optional_sections)}
"""

    logger.debug(f"[get_slide_revision_prompt] Final prompt:\n{prompt}")
    return prompt

def get_check_slide_prompt(slide_desc, has_material_images, with_template=True):
    task = (
        "Your objective is to verify that the presentation slide is free of typographical errors"
    )
    if has_material_images:
        task += " Ensure that all material images are present and correctly displayed."
    if with_template:
        task += " Additionally, verify that the slide is visually consistent with the provided template."

    prompt = f"""\
Role: You are an expert Presentation Quality Assurance (QA) analyst.
Task: {task}

The target slide is described as follows:
<slide_description>
{slide_desc}
</slide_description>

Output Format:
Return only "Yes" if all criteria are met; otherwise, return "No. a modification prompt".
"""
    return prompt

def get_evaluate_slide_prompt(
    slide_desc: str,
    has_material_images: bool,
    with_template: bool = True,
) -> str:
    """
    Generate a strict QA evaluation prompt for presentation slides.
    """

    checks = [
        "Check whether all required text content is present, accurate, and correctly written.",
        "Check whether the slide layout supports the intended academic message clearly and readably.",
        "Check whether the slide includes an appropriate supporting figure or table when the content warrants one. "
        "Do not require a figure or table for title slides or simple transition slides, but flag missing, irrelevant, "
        "or non-supportive visuals when a visual aid is needed to communicate the main claim, comparison, process, or result."
    ]

    if with_template:
        checks.append(
            "Strictly check conformity to the provided visual template, including "
            "aspect_ratio, color scheme, typography, layout structure, alignment, spacing, "
            "and visual hierarchy."
        )

    task = " ".join(checks)

    scoring_rubric = (
        "Scoring Guidelines:\n"
        "- 9-10: Excellent, fully usable, only negligible issues if any.\n"
        "- 7-8: Good, minor issues remain.\n"
        "- 4-6: Noticeable problems that require correction before acceptance.\n"
        "- 1-3: Major failure or strong non-compliance."
    )

    output_format = """\
Output Format (Strict JSON only):
{
  "summary": "One short sentence summarizing the most important findings.",
  "detailed_scores": {
    "content_coverage": 1-10,
    "text_accuracy": 1-10,
    "layout_structure": 1-10,
    "visual_hierarchy": 1-10,
    "readability": 1-10,
    "template_alignment": 1-10 or null
  },
  "issues": [
    {
      "category": "content_coverage|text_accuracy|layout_structure|visual_hierarchy|readability|template_alignment",
      "severity": "critical|major|minor",
      "affects": "content|style|both",
      "evidence": "Short evidence grounded in the image.",
      "fix": "Short imperative fix."
    }
  ],
  "revision_plan": {
    "priority_actions": [
      "Action 1",
      "Action 2"
    ],
    "style_patch_hints": [
      "Generalizable template/style rule 1",
      "Generalizable template/style rule 2"
    ]
  },
  "instruction": "One concise imperative instruction for backward compatibility."
}

Constraints:
- Output ONLY valid JSON.
- Do NOT include explanations, markdown, or additional text.
- Base every issue on visible evidence in the evaluated slide.
- If the slide should contain a supporting figure or table but does not, report it as a `content_coverage` issue.
- If a figure or table is present but irrelevant, misleading, or does not support the main message, report it as a `content_coverage` issue.
- If a figure or table exists but is unreadable, badly placed, or harms clarity, report it as a `layout_structure` or `visual_hierarchy` issue.
- Keep `priority_actions` limited to the highest-value 2-4 actions.
- Keep `style_patch_hints` generalizable across future slides, not slide-specific.
- Return only the fine-grained `detailed_scores`; do not output any total score or mode decision.
"""

    prompt = f"""\
Role: You are an expert Presentation Quality Assurance analyst for academic slide generation.
Context: This evaluation is part of an automated academic paper-to-presentation pipeline.
Task: {task}

{scoring_rubric}

Evaluation Boundaries:
- You are evaluating correctness and compliance only.
- Do not suggest stylistic enhancements beyond required fixes.
- Do not assume errors exist if none are found.

The following is the academic slide description to evaluate against:
<slide_description>
{slide_desc}
</slide_description>

{output_format}
"""

    return prompt

