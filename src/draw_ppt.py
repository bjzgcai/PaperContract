# Author: jingqiwu2020@163.com
import json
import os
import re
import shutil
import subprocess
import tempfile
import textwrap

from rapidfuzz import fuzz
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.enum.shapes import MSO_SHAPE
from pdf2image import convert_from_path
from PIL import Image

from src.banana_util import merge_slides, pdf_convert_from_path

SLIDE_HEIGHT = Inches(7.5)
SLIDE_WIDTH = Inches(13.333333)
CONTENT_LEFT = Inches(0.5)
CONTENT_RIGHT = Inches(0.5)
CONTENT_WIDTH = SLIDE_WIDTH - CONTENT_LEFT - CONTENT_RIGHT
HEADER_BAR_HEIGHT = Inches(0.95)
HEADER_TEXT_LEFT = Inches(0.5)
HEADER_TEXT_TOP = Inches(0.16)
HEADER_TEXTBOX_HEIGHT = Inches(0.9)
CONTENT_TOP = HEADER_BAR_HEIGHT + Inches(0.22)
CONTENT_BOTTOM = SLIDE_HEIGHT - Inches(0.3)
MATERIAL_LEFT = Inches(1.2)
MATERIAL_WIDTH = SLIDE_WIDTH - Inches(2.4)
MATERIAL_FILL = RGBColor(0xD9, 0xE8, 0xF6)
HEADER_FILL = RGBColor(0, 76, 153)
KEYWORD_COLOR = RGBColor(0, 76, 153)
ACCENT_COLOR = RGBColor(0xC4, 0x39, 0x17)


def _title_font_size(title, cover=False):
    length = len(str(title or "").strip())
    if cover:
        if length > 110:
            return 24
        if length > 85:
            return 28
        if length > 60:
            return 32
        return 36
    if length > 80:
        return 22
    if length > 60:
        return 24
    if length > 40:
        return 26
    return 28


def _title_box_height(title, cover=False):
    length = len(str(title or "").strip())
    if cover:
        return Inches(1.9) if length > 85 else Inches(1.45)
    return Inches(1.15) if length > 60 else HEADER_TEXTBOX_HEIGHT


def _text_style(text_block, has_images=False, has_table=False):
    bullets = (text_block or {}).get("bullets") or []
    caption = str((text_block or {}).get("caption", "")).strip()
    def _bullet_text(b):
        if isinstance(b, dict):
            return str(b.get("content", "")).strip()
        return str(b or "").strip()
    max_bullet_len = max((len(_bullet_text(b)) for b in bullets), default=0)
    bullet_count = len(bullets)

    caption_size = 26
    bullet_size = 22
    if has_images or has_table:
        caption_size = 24
        bullet_size = 20
    if bullet_count >= 3 or max_bullet_len > 70:
        bullet_size -= 2
    if bullet_count >= 4 or max_bullet_len > 100 or len(caption) > 55:
        caption_size -= 2
        bullet_size -= 1
    bullet_size = max(14, bullet_size)
    caption_size = max(18, caption_size)
    return {
        "caption_size": caption_size,
        "bullet_size": bullet_size,
    }


def _material_panel_height(has_table=False, image_count=0):
    if has_table:
        return Inches(2.6)
    if image_count >= 2:
        return Inches(3.7)
    if image_count == 1:
        return Inches(3.5)
    return Inches(0)


def _wrap_lines(text, chars_per_line):
    text = str(text or "").strip()
    if not text:
        return 0
    return max(1, len(textwrap.wrap(text, width=max(18, chars_per_line), break_long_words=False)))


def _chars_per_line(font_size, base=88):
    return max(20, int(base * 18 / max(font_size, 1)))
# =====================================================================
# Utility: highlight keywords inside a bullet paragraph
# =====================================================================
def add_highlighted_bullet(tf, line, keywords, font_size=18):
    """Add a bullet line with keyword highlighting."""
    keywords = [kw for kw in (keywords or []) if kw]
    p = tf.add_paragraph()
    p.level = 0
    p.space_after = 0
    if not keywords:
        p.text = f"- {line}"
        p.font.size = Pt(font_size)
        p.font.bold = False
        p.font.color.rgb = RGBColor(0, 0, 0)
        return

    p.text = "- "   # we manually build runs

    words = line.split()
    for w in words:
        run = p.add_run()
        run.text = w + " "

        font = run.font
        font.size = Pt(font_size)

        # highlight rule
        if any(kw in w.lower() for kw in keywords):
            font.bold = True
            font.color.rgb = KEYWORD_COLOR
        else:
            font.bold = False
            font.color.rgb = RGBColor(0, 0, 0)


# =====================================================================
# Insert image (with pdf → png auto conversion)
# =====================================================================
def insert_image(slide, img_path,height,width,num, top,left):
    if not os.path.exists(img_path):
        print(f"Warning: image not found, skipping: {img_path}")
        return top, left, Inches(0)

    try:
        if img_path.endswith(".pdf"):
            image = pdf_convert_from_path(img_path, dpi=200)[0]
            png_path = img_path.replace(".pdf", ".png")
            image.save(png_path)
            img_path = png_path
        else:
            image = Image.open(img_path)
    except Exception as e:
        print(f"Warning: failed to load image {img_path}, skipping: {e}")
        return top, left, Inches(0)

    w, h = image.size
    
    if w /h > 1.5 or num == 1:
        new_h = min(height / max(num, 1), width / w * h)
        new_w =  new_h/h*w
        l = left + max(0, (width - new_w) / 2)
        slide.shapes.add_picture(img_path, l, top, height=new_h)

        top = top + new_h + Inches(0.2)
    else:
        new_w = min(width / max(num, 1) - Inches(0.2), height / h * w)
        new_h = new_w/w*h
        slide.shapes.add_picture(img_path, left, top, width=new_w)

        left = left + new_w +Inches(0.2)
    return top,left, new_h

# =====================================================================
# Insert table
# =====================================================================

def _normalize_table_data(table_data):
    normalized = []
    max_cols = 0
    for row in table_data or []:
        if isinstance(row, (list, tuple)):
            normalized_row = ["" if cell is None else str(cell) for cell in row]
        else:
            normalized_row = ["" if row is None else str(row)]
        normalized.append(normalized_row)
        max_cols = max(max_cols, len(normalized_row))

    if max_cols == 0:
        return []

    return [row + [""] * (max_cols - len(row)) for row in normalized]


def insert_table(slide, table_data, top):
    table_data = _normalize_table_data(table_data)
    if not table_data:
        return

    rows = len(table_data)
    cols = len(table_data[0])
    font_size = 14
    if cols >= 5:
        font_size = 12
    if rows >= 6:
        font_size = min(font_size, 11)

    table_shape = slide.shapes.add_table(
        rows,
        cols,
        CONTENT_LEFT,
        top,
        CONTENT_WIDTH,
        Inches(1.2),
    )
    table = table_shape.table
    for r in range(rows):
        for c in range(cols):
            cell = table.cell(r, c)
            cell.text_frame.word_wrap = True
            cell.text = table_data[r][c]
            cell.text_frame.paragraphs[0].font.size = Pt(font_size)
            cell.text_frame.paragraphs[0].font.bold = (r == 0)  # bold header


def estimate_table_height(table_data):
    table_data = _normalize_table_data(table_data)
    if not table_data:
        return Inches(0)
    rows = len(table_data)
    cols = len(table_data[0])
    row_height = 0.42 if cols >= 5 else 0.34
    if rows >= 6:
        row_height = max(0.3, row_height - 0.03)
    return Inches(rows * row_height + 0.15)


def add_material_panel(slide, top, height):
    panel = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE,
        MATERIAL_LEFT,
        top,
        MATERIAL_WIDTH,
        height,
    )
    panel.fill.solid()
    panel.fill.fore_color.rgb = MATERIAL_FILL
    panel.line.fill.background()
    return panel


def add_header_bar(slide):
    bar = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE,
        0,
        0,
        SLIDE_WIDTH,
        HEADER_BAR_HEIGHT,
    )
    bar.fill.solid()
    bar.fill.fore_color.rgb = HEADER_FILL
    bar.line.fill.background()
    return bar


# =====================================================================
# Insert bullet blocks
# =====================================================================
# ------------------------------------------------------
# Compute text height
# ------------------------------------------------------
def calc_text_height(block, caption_size=24, bullet_size=18):
    caption = str((block or {}).get("caption", "")).strip()
    bullets = (block or {}).get("bullets") or []
    h = 0.15
    h += _wrap_lines(caption, _chars_per_line(caption_size, base=72)) * (caption_size / 42.0)
    for b in bullets:
        text = b.get("content", "") if isinstance(b, dict) else str(b or "")
        line_count = _wrap_lines(text, _chars_per_line(bullet_size, base=90))
        h += line_count * (bullet_size / 36.0) + 0.08
    return Inches(h)


def insert_text_block(slide, text_block, top_start, text_style=None):
    text_style = text_style or _text_style(text_block)
    left = MATERIAL_LEFT
    width = MATERIAL_WIDTH
    height = calc_text_height(
        text_block,
        caption_size=text_style["caption_size"],
        bullet_size=text_style["bullet_size"],
    ) + Inches(0.1)

    txbox = slide.shapes.add_textbox(left, top_start, width, height)
    tf = txbox.text_frame
    tf.clear()
    tf.margin_top = 0
    tf.word_wrap = True
    tf.paragraphs[0].space_after = 0
    caption_p = tf.paragraphs[0]
    caption_p.text = text_block["caption"]
    caption_p.font.bold = True
    caption_p.font.size = Pt(text_style["caption_size"])
    
    bullets = text_block["bullets"]
    for b in bullets:
        if isinstance(b, dict):
            content = b.get("content", "")
            kw = [k.strip().lower() for k in b.get("keywords", "").split(",")]
        else:
            content = str(b or "")
            kw = []
        add_highlighted_bullet(tf, content, kw, font_size=text_style["bullet_size"])
def open_slide(prs,title,authors,institution):
    slide = prs.slides.add_slide(prs.slide_layouts[1])  # blank layout
    top = Inches(1.25)
    left = CONTENT_LEFT
    width = CONTENT_WIDTH
    height = Inches(2.1)
    title_size = _title_font_size(title, cover=True)

    txbox = slide.shapes.add_textbox(left,top ,width, height)
    tf = txbox.text_frame
    tf.clear()
    tf.word_wrap = True

    caption_p = tf.paragraphs[0]
    caption_p.text = title
    caption_p.font.bold = True
    caption_p.font.size = Pt(title_size)
    caption_p.font.color.rgb = HEADER_FILL
    caption_p.alignment = PP_ALIGN.CENTER
    # line

    line = slide.shapes.add_shape(
        MSO_SHAPE.LINE_INVERSE,
        left,    # left
        top + _title_box_height(title, cover=True),    # top
        width,    # width
        Pt(1)         # height（线粗细）
    )

    # 设置颜色和宽度
    line.line.color.rgb = RGBColor(0, 0, 0)
    line.line.width = Pt(2)

    # authors
    top = top + _title_box_height(title, cover=True) + Inches(0.35)
    height = Inches(1.5)

    txbox = slide.shapes.add_textbox(left,top, width, height)
    tf = txbox.text_frame
    tf.clear()
    tf.word_wrap = True

    caption_p = tf.paragraphs[0]
    caption_p.text = authors+"\n" + institution
    caption_p.alignment = PP_ALIGN.CENTER
    caption_p.font.size = Pt(18)

def new_slide(prs,chapter):
    slide = prs.slides.add_slide(prs.slide_layouts[1])  # blank layout
    add_header_bar(slide)

    title_height = _title_box_height(chapter, cover=False)
    txbox = slide.shapes.add_textbox(
        HEADER_TEXT_LEFT,
        HEADER_TEXT_TOP,
        SLIDE_WIDTH - HEADER_TEXT_LEFT - Inches(0.6),
        title_height,
    )
    tf = txbox.text_frame
    tf.margin_top = 0
    tf.margin_left = 0
    tf.word_wrap = True
    tf.clear()

    caption_p = tf.paragraphs[0]
    caption_p.text = chapter
    caption_p.font.bold = True
    caption_p.font.size = Pt(_title_font_size(chapter, cover=False))
    caption_p.alignment = PP_ALIGN.LEFT

    caption_p.font.color.rgb = RGBColor(255,255,255)
    return CONTENT_LEFT, CONTENT_TOP, slide # left,top,slide


def _is_legacy_frame_format(data):
    if not isinstance(data, dict):
        return False
    sections = data.get("sections") or []
    return bool(sections and isinstance(sections[0], dict) and "presentation" in sections[0])


def _normalize_metadata_list(value):
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    text = str(value).strip()
    return [text] if text else []


def _normalize_authors(value):
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if value is None:
        return ""
    return str(value).strip()


def _extract_top_level_metadata(item):
    if not isinstance(item, dict):
        return {"title": "", "authors": "", "institutions": []}
    return {
        "title": str(item.get("title", "")).strip(),
        "authors": _normalize_authors(item.get("authors")),
        "institutions": _normalize_metadata_list(item.get("institutions")),
    }


def _normalize_script_payload(data):
    if isinstance(data, dict):
        normalized = _extract_top_level_metadata(data)
        sections = data.get("sections")
        normalized["sections"] = [section for section in sections if isinstance(section, dict)] if isinstance(sections, list) else []
        return normalized

    if isinstance(data, list):
        metadata = {"title": "", "authors": "", "institutions": []}
        sections = []
        for idx, item in enumerate(data):
            if not isinstance(item, dict):
                continue

            nested_sections = item.get("sections")
            if isinstance(nested_sections, list):
                nested_payload = _normalize_script_payload(item)
                if not metadata["title"]:
                    metadata["title"] = nested_payload["title"]
                if not metadata["authors"]:
                    metadata["authors"] = nested_payload["authors"]
                if not metadata["institutions"]:
                    metadata["institutions"] = nested_payload["institutions"]
                sections.extend(nested_payload["sections"])
                continue

            has_section_content = any(
                key in item for key in ("chapter", "narration", "visual_text", "visual_elements", "presentation")
            )
            has_metadata = any(key in item for key in ("title", "authors", "institutions"))

            if idx == 0 and has_metadata:
                item_metadata = _extract_top_level_metadata(item)
                if item_metadata["title"]:
                    metadata["title"] = item_metadata["title"]
                if item_metadata["authors"]:
                    metadata["authors"] = item_metadata["authors"]
                if item_metadata["institutions"]:
                    metadata["institutions"] = item_metadata["institutions"]
                if not has_section_content:
                    continue

            if has_section_content or not has_metadata:
                sections.append(item)

        metadata["sections"] = sections
        return metadata

    return {"title": "", "authors": "", "institutions": [], "sections": []}


def _save_slide_script_manifest(slide_scripts, output_path):
    manifest = {
        "slides": [
            {
                "slide_index": idx,
                "narration": str(narration or "").strip(),
            }
            for idx, narration in enumerate(slide_scripts)
        ]
    }
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)


def _find_soffice_binary():
    for candidate in ("soffice", "libreoffice"):
        resolved = shutil.which(candidate)
        if resolved:
            return resolved
    return None


def resolve_logo_path(institutions, logo_dir="uni-logo"):
    institutions = institutions or []
    if not institutions or not os.path.isdir(logo_dir):
        return None

    first_institution = str(institutions[0]).strip()
    if not first_institution:
        return None

    logo_path = os.path.join(logo_dir, f"{first_institution}.png")
    if os.path.exists(logo_path):
        return logo_path

    candidates = [f[:-4] for f in os.listdir(logo_dir) if f.endswith(".png")]
    best_match = None
    best_score = 0
    for candidate in candidates:
        score = fuzz.partial_ratio(first_institution, candidate)
        if score > best_score:
            best_score = score
            best_match = candidate
    if best_match and best_score >= 90:
        print(f"Fuzzy matched logo: {best_match} (score: {best_score})")
        return os.path.join(logo_dir, f"{best_match}.png")

    print(f"Logo not found for: {first_institution}")
    return None


def overlay_logo_on_exported_slides(output_dir, logo_path, prefix="final_"):
    if not logo_path or not os.path.exists(logo_path):
        return

    for name in os.listdir(output_dir):
        if not re.fullmatch(rf"{re.escape(prefix)}\d+\.png", name):
            continue
        slide_path = os.path.join(output_dir, name)
        logo_img = Image.open(logo_path).convert("RGBA")
        slide_img = Image.open(slide_path).convert("RGBA")
        if logo_img.width / logo_img.height < 1.5:
            logo_h = int(slide_img.height * 0.1)
            logo_w = int(logo_img.width * logo_h / logo_img.height)
        else:
            logo_w = int(slide_img.width * 0.15)
            logo_h = int(logo_img.height * logo_w / logo_img.width)
        logo_img = logo_img.resize((logo_w, logo_h), Image.LANCZOS)

        padding = int(min(logo_w, logo_h) * 0.1)
        bg_w = logo_w + 2 * padding
        bg_h = logo_h + 2 * padding
        white_bg = Image.new("RGBA", (bg_w, bg_h), (255, 255, 255, 255))
        white_bg.paste(logo_img, (padding, padding), logo_img)

        x = slide_img.width - bg_w
        y = 0
        slide_img.paste(white_bg, (x, y), white_bg)
        slide_img.convert("RGB").save(slide_path)


def export_ppt_to_images(ppt_path, output_dir, prefix="final_", dpi=200):
    soffice_bin = _find_soffice_binary()
    if not soffice_bin:
        raise RuntimeError(
            "LibreOffice is required to export PPT to slide images, but no `soffice` binary was found in PATH."
        )

    os.makedirs(output_dir, exist_ok=True)
    for name in os.listdir(output_dir):
        if re.fullmatch(rf"{re.escape(prefix)}\d+\.png", name):
            os.remove(os.path.join(output_dir, name))

    with tempfile.TemporaryDirectory() as temp_dir:
        subprocess.run(
            [
                soffice_bin,
                "--headless",
                "--convert-to",
                "pdf",
                ppt_path,
                "--outdir",
                temp_dir,
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        pdf_name = os.path.splitext(os.path.basename(ppt_path))[0] + ".pdf"
        pdf_path = os.path.join(temp_dir, pdf_name)
        if not os.path.exists(pdf_path):
            raise RuntimeError(f"Failed to export {ppt_path} to PDF via LibreOffice.")

        images = convert_from_path(pdf_path, dpi=dpi)
        slide_paths = []
        for idx, image in enumerate(images):
            slide_path = os.path.join(output_dir, f"{prefix}{idx}.png")
            image.convert("RGB").save(slide_path)
            slide_paths.append(slide_path)
        if slide_paths:
            merge_slides(output_dir, slide_paths)
        return slide_paths


def _generate_legacy_ppt(data, prs, root):
    slide_scripts = []
    open_slide(prs, data["title"], data["authors"], data["institutions"])
    cur_script = data["sections"][0]["presentation"][0]["narration"]

    for section in data["sections"][1:-1]:
        chapter = section["chapter"]

        left, top, slide = new_slide(prs, chapter)
        slide_scripts.append(cur_script)
        cur_script = ""
        for plan in section["presentation"]:
            visual = plan["visual_elements"]

            if "table" in visual and len(visual["table"]) > 0:
                if len(visual["table"][0]) >= 5:
                    estimate_hight = Inches(0.5 * len(visual["table"]) + 0.2)
                else:
                    estimate_hight = Inches(0.3 * len(visual["table"]) + 0.2)
                if top + estimate_hight > SLIDE_HEIGHT:
                    left, top, slide = new_slide(prs, chapter)
                    slide_scripts.append(cur_script)
                    cur_script = ""

                insert_table(slide, visual["table"], top)
                top += estimate_hight

            if "image_path" in visual and len(visual["image_path"]) > 0:
                height = Inches(3.2) if top <= CONTENT_TOP + Inches(0.01) else SLIDE_HEIGHT - top
                if height < Inches(2.5):
                    left, top, slide = new_slide(prs, chapter)
                    slide_scripts.append(cur_script)
                    cur_script = ""

                width = CONTENT_WIDTH

                for img in visual["image_path"]:
                    top, left, new_h = insert_image(
                        slide,
                        os.path.join(root, img),
                        height,
                        width,
                        len(visual["image_path"]),
                        top,
                        left,
                    )
                if left != Inches(0.5):
                    top += new_h

            estimate_hight = calc_text_height(plan["visual_text"])
            if top + estimate_hight > SLIDE_HEIGHT:
                cur_script += plan["narration"]
                continue
            insert_text_block(slide, plan["visual_text"], top)
            top += estimate_hight
            cur_script += plan["narration"]

    open_slide(prs, "Thank you!", "", "")
    slide_scripts.append(cur_script)
    slide_scripts.append(data["sections"][-1]["presentation"][0]["narration"])
    return slide_scripts


def _generate_script_json_ppt(data, prs, root):
    slide_scripts = []
    sections = data.get("sections") or []
    if not sections:
        open_slide(prs, data.get("title", ""), "", "")
        return slide_scripts

    authors = data.get("authors", [])
    if isinstance(authors, list):
        authors = ", ".join(str(author) for author in authors)
    institutions = data.get("institutions", [])
    if isinstance(institutions, list):
        institutions = ", ".join(str(inst) for inst in institutions)

    open_slide(prs, data.get("title", ""), authors, institutions)
    slide_scripts.append(str(sections[0].get("narration", "")).strip())

    for section in sections[1:]:
        chapter = section.get("chapter", "")
        left, top, slide = new_slide(prs, chapter)
        cur_script = str(section.get("narration", "")).strip()
        visual = section.get("visual_elements") or {}
        visual_text = section.get("visual_text") or {"caption": "", "bullets": []}
        has_table = bool(visual.get("table"))
        has_images = bool(visual.get("image_path"))
        text_style = _text_style(visual_text, has_images=has_images, has_table=has_table)
        text_height = calc_text_height(
            visual_text,
            caption_size=text_style["caption_size"],
            bullet_size=text_style["bullet_size"],
        ) if visual_text else Inches(0)
        table_gap = Inches(0.18) if has_table and visual_text else Inches(0)
        image_gap = Inches(0.18) if has_images and visual_text else Inches(0)

        if has_table:
            estimate_hight = estimate_table_height(visual["table"])
            insert_table(slide, visual["table"], top)
            top += estimate_hight + table_gap

        if has_images:
            available_height = CONTENT_BOTTOM - top
            reserved_text_height = text_height + image_gap
            panel_height = min(
                _material_panel_height(has_table=has_table, image_count=len(visual["image_path"])),
                max(Inches(2.4), available_height - reserved_text_height),
            )
            panel_height = max(Inches(2.4), panel_height)
            add_material_panel(slide, top, panel_height)
            max_image_height = panel_height - Inches(0.35)
            width = MATERIAL_WIDTH - Inches(0.3)
            left = MATERIAL_LEFT + Inches(0.15)
            image_top = top + Inches(0.18)
            for img in visual["image_path"]:
                image_top, left, new_h = insert_image(
                    slide,
                    os.path.join(root, img),
                    max_image_height,
                    width,
                    len(visual["image_path"]),
                    image_top,
                    left,
                )
            top += panel_height
            if visual_text:
                top += image_gap

        if visual_text:
            insert_text_block(slide, visual_text, top, text_style=text_style)

        slide_scripts.append(cur_script)

    return slide_scripts

# =====================================================================
# Generate PPT from frame.json
# =====================================================================
def generate_ppt(frame_json_path, save_path, root="../assets/demo/latex_proj"):
    prs = Presentation()
    prs.slide_width = SLIDE_WIDTH
    prs.slide_height = SLIDE_HEIGHT

    with open(frame_json_path, "r", encoding="utf-8") as f:
        data = _normalize_script_payload(json.load(f))
    if _is_legacy_frame_format(data):
        slide_scripts = _generate_legacy_ppt(data, prs, root)
    else:
        slide_scripts = _generate_script_json_ppt(data, prs, root)
    prs.save(save_path)
    print("Saved:", save_path, len(slide_scripts))
    return slide_scripts


def _extract_institutions_for_logo(data):
    institutions = _normalize_script_payload(data).get("institutions") or []
    if isinstance(institutions, list):
        return [str(inst) for inst in institutions if str(inst).strip()]
    if str(institutions).strip():
        return [str(institutions)]
    return []


def generate_ppt_assets(frame_json_path, save_path, image_output_dir, root="../assets/demo/latex_proj",
                        slide_script_path=None, export_dpi=200, logo_dir="uni-logo"):
    with open(frame_json_path, "r", encoding="utf-8") as f:
        data = _normalize_script_payload(json.load(f))
    logo_path = resolve_logo_path(_extract_institutions_for_logo(data), logo_dir=logo_dir)
    slide_scripts = generate_ppt(frame_json_path, save_path, root=root)
    slide_script_path = slide_script_path or os.path.join(os.path.dirname(save_path), "slide_script.json")
    _save_slide_script_manifest(slide_scripts, slide_script_path)
    export_ppt_to_images(save_path, image_output_dir, dpi=export_dpi)
    overlay_logo_on_exported_slides(image_output_dir, logo_path)
    return slide_scripts
