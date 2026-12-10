import os
import re
import shutil
import sys
from pathlib import Path
from urllib.parse import unquote


STOP_HEADINGS = {
    "references",
    "appendix",
    "appendices",
    "supplementary material",
    "supplementary materials",
}
HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+(.*\S)\s*$")
IMAGE_LINK_RE = re.compile(r"!\[[^\]]*\]\(([^)]+)\)")
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tif", ".tiff"}
DEFAULT_DOCLING_IMAGE_SCALE = 4.0


def _load_docling():
    try:
        from docling.datamodel.base_models import InputFormat
        from docling.datamodel.pipeline_options import PdfPipelineOptions
        from docling.document_converter import DocumentConverter, PdfFormatOption
        from docling_core.types.doc import ImageRefMode
        return DocumentConverter, PdfFormatOption, ImageRefMode, InputFormat, PdfPipelineOptions
    except ImportError:
        vendored_root = Path(__file__).resolve().parent / "evaluation" / "PresentQuiz"
        if vendored_root.is_dir() and str(vendored_root) not in sys.path:
            sys.path.insert(0, str(vendored_root))
        try:
            from docling.datamodel.base_models import InputFormat
            from docling.datamodel.pipeline_options import PdfPipelineOptions
            from docling.document_converter import DocumentConverter, PdfFormatOption
            from docling_core.types.doc import ImageRefMode
            return (
                DocumentConverter,
                PdfFormatOption,
                ImageRefMode,
                InputFormat,
                PdfPipelineOptions,
            )
        except ImportError as exc:
            raise RuntimeError(
                "Docling is required for PDF conversion. Install `docling` in the active environment."
            ) from exc


def _enable_docling_hf_cache_first():
    try:
        from docling.models.utils import hf_model_download as hf_dl
        from huggingface_hub import snapshot_download
        from huggingface_hub.utils import LocalEntryNotFoundError, disable_progress_bars
    except ImportError:
        return

    if getattr(hf_dl.download_hf_model, "_cache_first_patched", False):
        return

    def cache_first_download_hf_model(
        repo_id: str,
        local_dir: Path | None = None,
        force: bool = False,
        progress: bool = False,
        revision: str | None = None,
    ) -> Path:
        if not progress:
            disable_progress_bars()

        cache_error = None
        if not force:
            try:
                download_path = snapshot_download(
                    repo_id=repo_id,
                    local_dir=local_dir,
                    revision=revision,
                    local_files_only=True,
                )
                print(f"[pdf2md] Docling cache hit: {repo_id}")
                return Path(download_path)
            except LocalEntryNotFoundError as exc:
                cache_error = exc

        try:
            download_path = snapshot_download(
                repo_id=repo_id,
                force_download=force,
                local_dir=local_dir,
                revision=revision,
            )
            return Path(download_path)
        except Exception as exc:
            if cache_error is not None:
                raise RuntimeError(
                    f"Docling model cache miss for {repo_id}, and online download also failed."
                ) from exc
            raise

    cache_first_download_hf_model._cache_first_patched = True
    hf_dl.download_hf_model = cache_first_download_hf_model


def _get_docling_image_scale() -> float:
    raw_value = os.environ.get("PDF2MD_DOCLING_IMAGE_SCALE", str(DEFAULT_DOCLING_IMAGE_SCALE))
    try:
        value = float(raw_value)
    except ValueError:
        value = DEFAULT_DOCLING_IMAGE_SCALE
    return max(1.0, value)


def _build_converter(out_dir: Path, enable_table_structure: bool = True):
    DocumentConverter, PdfFormatOption, ImageRefMode, InputFormat, PdfPipelineOptions = _load_docling()
    _enable_docling_hf_cache_first()
    pipeline_options = PdfPipelineOptions()
    if hasattr(pipeline_options, "do_table_structure"):
        pipeline_options.do_table_structure = enable_table_structure
    if hasattr(pipeline_options, "generate_page_images"):
        pipeline_options.generate_page_images = True
    if hasattr(pipeline_options, "generate_picture_images"):
        pipeline_options.generate_picture_images = True
    if hasattr(pipeline_options, "generate_table_images"):
        pipeline_options.generate_table_images = enable_table_structure
    if hasattr(pipeline_options, "images_scale"):
        pipeline_options.images_scale = _get_docling_image_scale()

    table_options = getattr(pipeline_options, "table_structure_options", None)
    if enable_table_structure and table_options is not None and hasattr(table_options, "do_cell_matching"):
        table_options.do_cell_matching = True

    converter = DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options),
        }
    )
    return converter, ImageRefMode


def _should_retry_without_table_structure(exc: Exception) -> bool:
    if not isinstance(exc, FileNotFoundError):
        return False

    missing_path = str(exc)
    return "tableformer" in missing_path or "tm_config.json" in missing_path


def _normalize_heading_text(text: str) -> str:
    return text.strip().lower().rstrip(":")


def _should_stop_at_line(line: str) -> bool:
    heading_match = HEADING_RE.match(line)
    if heading_match:
        return _normalize_heading_text(heading_match.group(1)) in STOP_HEADINGS

    stripped = line.strip()
    if stripped and len(stripped.split()) <= 3:
        return _normalize_heading_text(stripped) in STOP_HEADINGS
    return False


def _collapse_blank_lines(lines):
    normalized = []
    previous_blank = True
    for line in lines:
        stripped = line.strip()
        if not stripped:
            if not previous_blank:
                normalized.append("")
            previous_blank = True
            continue
        normalized.append(stripped)
        previous_blank = False
    return normalized


def _trim_tail_sections(markdown: str) -> str:
    kept_lines = []
    for line in markdown.splitlines():
        if _should_stop_at_line(line):
            break
        kept_lines.append(line)
    return "\n\n".join(_collapse_blank_lines(kept_lines))


def _cleanup_generated_artifacts(out_dir: Path):
    for path in sorted(out_dir.rglob("*"), key=lambda p: len(p.parts), reverse=True):
        if path.is_dir() and "artifacts" in path.name:
            try:
                path.rmdir()
            except OSError:
                pass


def _safe_resolve(base_dir: Path, ref: str):
    cleaned = ref.strip()
    if cleaned.startswith("<") and cleaned.endswith(">"):
        cleaned = cleaned[1:-1]
    if cleaned.startswith(("http://", "https://", "data:", "#")):
        return None

    candidate = (base_dir / unquote(cleaned)).resolve()
    try:
        candidate.relative_to(base_dir.resolve())
    except ValueError:
        return None
    return candidate


def _next_image_name(images_dir: Path, index: int, original_name: str) -> str:
    suffix = Path(original_name).suffix.lower() or ".png"
    while True:
        candidate = f"img_{index:03d}{suffix}"
        if not (images_dir / candidate).exists():
            return candidate
        index += 1


def _rewrite_referenced_images(markdown: str, out_dir: Path) -> str:
    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    moved_refs = {}
    moved_sources = {}
    next_index = 1

    def replace(match):
        nonlocal next_index
        raw_ref = match.group(1)
        if raw_ref in moved_refs:
            return match.group(0).replace(raw_ref, moved_refs[raw_ref], 1)

        src = _safe_resolve(out_dir, raw_ref)
        if src is None or not src.is_file() or src.suffix.lower() not in IMAGE_EXTENSIONS:
            return match.group(0)

        src_key = str(src)
        if src_key in moved_sources:
            new_ref = moved_sources[src_key]
            moved_refs[raw_ref] = new_ref
            return match.group(0).replace(raw_ref, new_ref, 1)

        dest_name = _next_image_name(images_dir, next_index, src.name)
        next_index += 1
        dest = images_dir / dest_name
        if src != dest:
            shutil.move(str(src), str(dest))
        new_ref = f"images/{dest_name}"
        moved_refs[raw_ref] = new_ref
        moved_sources[src_key] = new_ref
        return match.group(0).replace(raw_ref, new_ref, 1)

    rewritten = IMAGE_LINK_RE.sub(replace, markdown)
    _cleanup_generated_artifacts(out_dir)
    return rewritten


def pdf_to_markdown(pdf_path: str, out_dir: str) -> str:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    images_dir = out_path / "images"
    if images_dir.is_dir():
        shutil.rmtree(images_dir)

    converter, image_ref_mode = _build_converter(out_path, enable_table_structure=True)
    try:
        conv_res = converter.convert(pdf_path)
    except Exception as exc:
        if not _should_retry_without_table_structure(exc):
            raise
        print("[pdf2md] Missing Docling table artifacts; retrying with table structure disabled.")
        converter, image_ref_mode = _build_converter(out_path, enable_table_structure=False)
        conv_res = converter.convert(pdf_path)
    status = getattr(conv_res, "status", None)
    status_name = getattr(status, "name", str(status)) if status is not None else "SUCCESS"
    if not str(status_name).endswith("SUCCESS"):
        raise RuntimeError(f"Docling conversion failed: {status_name}")

    md_path = out_path / "paper.md"
    conv_res.document.save_as_markdown(md_path, image_mode=image_ref_mode.REFERENCED)

    markdown = md_path.read_text(encoding="utf-8")
    markdown = _rewrite_referenced_images(markdown, out_path)
    markdown = _trim_tail_sections(markdown)
    md_path.write_text(markdown, encoding="utf-8")
    return markdown


def process_folder(folder: str):
    pdf_path = os.path.join(folder, "paper.pdf")
    if not os.path.isfile(pdf_path):
        print(f"[skip] no paper.pdf in {folder}")
        return

    print(f"[processing] {os.path.basename(folder)}")
    md_content = pdf_to_markdown(pdf_path, folder)

    out_path = os.path.join(folder, "paper.md")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(md_content)

    img_dir = os.path.join(folder, "images")
    n_imgs = len(os.listdir(img_dir)) if os.path.isdir(img_dir) else 0
    print(f"[done] {n_imgs} images")


def main():
    if len(sys.argv) < 2:
        print("用法: python pdf2md.py <root_dir>")
        sys.exit(1)

    root = sys.argv[1]
    if not os.path.isdir(root):
        print(f"目录不存在: {root}")
        sys.exit(1)

    for name in sorted(os.listdir(root)):
        sub = os.path.join(root, name)
        if os.path.isdir(sub):
            process_folder(sub)


if __name__ == "__main__":
    main()
