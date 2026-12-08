"""
Faculty Marks Capture – Mobile Photo Friendly
==============================================
- Upload phone photos or PDFs of answer-sheet cover pages
- Gemini Vision OCR with Tesseract fallback
- Side-by-side photo + marks entry
- Supports part marks (a-j), question totals, half marks
- Excel export with auto-sum formulas
"""

import io
import os
import re
import json
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
import pytesseract
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

st.set_page_config(
    page_title="Faculty Marks Capture",
    page_icon="📷",
    layout="wide",
    initial_sidebar_state="expanded",
)

if "results" not in st.session_state:
    st.session_state.results = []
if "processed" not in st.session_state:
    st.session_state.processed = False
if "current_idx" not in st.session_state:
    st.session_state.current_idx = 0

GEMINI_API_KEY = st.secrets.get(
    "GEMINI_API_KEY",
    os.getenv("GEMINI_API_KEY", ""),
)

GEMINI_MODEL = "gemini-3.5-flash-lite"

OCR_PROMPT = """You are an OCR assistant for handwritten university answer-sheet cover pages.

Extract ONLY information visibly written on the image. Do not infer, guess, or invent values.

Return valid JSON only, with this exact structure:
{
  "name": string or "",
  "roll": string or "",
  "total_obtained": number or null,
  "questions": [
    {
      "question": 1,
      "parts": {"a": number or null, "b": number or null},
      "question_total": number or null
    }
  ],
  "confidence": "high" | "medium" | "low",
  "notes": string
}

Rules:
- Read handwritten red, blue, or black marks.
- If a question has individual part marks, fill "parts" and leave "question_total" null.
- If only a question total is written, fill "question_total" and leave all parts null.
- Accept 0.5, 1/2, and ½ as half marks; convert them to 0.5.
- Do not include crossed-out, ambiguous, or unreadable marks.
- If a field is not visible, use null or "".
- Include questions 1 through 10.
"""


def enhance_red_ink(img):
    rgb = img.convert("RGB")
    arr = np.array(rgb).astype(np.int16)
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    red_score = (r - g) + (r - b)
    mask = (red_score > 40) & (r > 60)
    out = np.ones_like(arr) * 255
    out[mask] = 0
    result = Image.fromarray(out.astype(np.uint8)).convert("L")
    result = ImageOps.autocontrast(result, cutoff=1)
    result = result.filter(ImageFilter.MedianFilter(size=3))
    result = ImageEnhance.Contrast(result).enhance(2.0)
    return result


def preprocess_general(img):
    img = img.convert("L")
    img = ImageOps.autocontrast(img, cutoff=2)
    img = ImageEnhance.Contrast(img).enhance(1.8)
    img = img.filter(ImageFilter.SHARPEN)
    return img


def downscale_for_vision(img, max_side=1600):
    img = ImageOps.exif_transpose(img).convert("RGB")
    width, height = img.size
    scale = max_side / max(width, height)
    if scale < 1:
        img = img.resize((int(width * scale), int(height * scale)), Image.LANCZOS)
    gray = img.convert("L")
    gray = ImageOps.autocontrast(gray, cutoff=1)
    gray = ImageEnhance.Contrast(gray).enhance(1.25)
    gray = gray.filter(ImageFilter.UnsharpMask(radius=1, percent=80, threshold=2))
    return gray


def image_to_jpeg_bytes(img, quality=88):
    buffer = io.BytesIO()
    img.save(buffer, format="JPEG", quality=quality, optimize=True)
    return buffer.getvalue()


def ocr_text(img, config="--psm 6"):
    try:
        return pytesseract.image_to_string(img, config=config)
    except Exception:
        return ""


def extract_name_roll(text):
    name, roll = "", ""
    clean = text.replace("|", " ").replace("_", " ")
    name_patterns = [
        r"(?:Name of Candidate|Name of Student|Candidate)[:\s\.]*([A-Za-z][A-Za-z\s]{1,28})",
        r"Name[:\s\.]+([A-Za-z][A-Za-z\s]{2,28})",
    ]
    for pattern in name_patterns:
        match = re.search(pattern, clean, re.I)
        if match:
            candidate = re.sub(r"[^A-Za-z\s]", "", match.group(1)).strip()
            if 2 < len(candidate) < 30:
                name = candidate.title()
                break
    roll_patterns = [
        r"(?:Roll\s*No|Roll\s*Number|Roll)[:\s\.]*([0-9A-Za-z]{6,18})",
        r"(2[Kk]\d{2}[A-Za-z]{2,8}\d{3,6})",
    ]
    for pattern in roll_patterns:
        match = re.search(pattern, clean, re.I)
        if match:
            roll = re.sub(r"\s+", "", match.group(1)).upper()
            break
    return name, roll


def parse_half(value):
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip().replace("½", "0.5").replace(" ", "")
    if "/" in text:
        try:
            numerator, denominator = text.split("/", 1)
            return float(numerator) / float(denominator)
        except Exception:
            return None
    try:
        return float(text)
    except Exception:
        return None


def gemini_vision_ocr(file_bytes):
    if not GEMINI_API_KEY:
        return {}
    try:
        from google import genai
        from google.genai import types
        client = genai.Client(api_key=GEMINI_API_KEY)
        original = Image.open(io.BytesIO(file_bytes)).convert("RGB")
        prepared = downscale_for_vision(original)
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=[
                types.Content(
                    role="user",
                    parts=[
                        types.Part.from_text(text=OCR_PROMPT),
                        types.Part.from_bytes(
                            data=image_to_jpeg_bytes(prepared),
                            mime_type="image/jpeg",
                        ),
                    ],
                )
            ],
            config=types.GenerateContentConfig(
                temperature=0,
                response_mime_type="application/json",
            ),
        )
        return json.loads(response.text or "{}")
    except Exception as error:
        st.warning(f"Gemini OCR failed: {error}")
        return {}


def normalize_vision_result(data, student):
    student["name"] = str(data.get("name") or "").strip()
    student["roll"] = str(data.get("roll") or "").strip().upper()
    total = data.get("total_obtained")
    student["total_obtained"] = parse_half(total) if total not in (None, "") else None
    for question in data.get("questions", []):
        try:
            q = int(question.get("question"))
        except (TypeError, ValueError):
            continue
        if not 1 <= q <= 10:
            continue
        parts = question.get("parts") or {}
        for part in "abcdefghij":
            student[f"q{q}{part}"] = parse_half(parts.get(part))
        student[f"q{q}_total"] = parse_half(question.get("question_total"))
    student["vision_confidence"] = data.get("confidence", "low")
    student["vision_notes"] = data.get("notes", "")
    return student


def empty_student(filename=""):
    student = {
        "filename": filename,
        "name": "",
        "roll": "",
        "status": "manual",
        "grand_total": 0.0,
        "total_obtained": None,
        "vision_confidence": "",
        "vision_notes": "",
    }
    for q in range(1, 11):
        for p in "abcdefghij":
            student[f"q{q}{p}"] = None
        student[f"q{q}_total"] = None
    return student


def calc_totals(student):
    grand_total = 0.0
    for q in range(1, 11):
        parts_sum = 0.0
        has_parts = False
        for p in "abcdefghij":
            value = student.get(f"q{q}{p}")
            if value is not None:
                try:
                    parts_sum += float(value)
                    has_parts = True
                except Exception:
                    pass
        if has_parts:
            student[f"q{q}_total"] = parts_sum
            grand_total += parts_sum
        else:
            question_total = student.get(f"q{q}_total")
            if question_total is not None:
                try:
                    grand_total += float(question_total)
                except Exception:
                    pass
            else:
                student[f"q{q}_total"] = 0
    student["grand_total"] = grand_total
    return student


def process_image(file_bytes, filename):
    student = empty_student(filename)
    try:
        vision_result = gemini_vision_ocr(file_bytes)
        if vision_result:
            student = normalize_vision_result(vision_result, student)
            student["status"] = (
                "vision_ocr"
                if student.get("vision_confidence") in ("high", "medium")
                else "vision_review"
            )
        else:
            image = Image.open(io.BytesIO(file_bytes)).convert("RGB")
            general = preprocess_general(image)
            red_ink = enhance_red_ink(image)
            text = "\n".join([
                ocr_text(general, "--psm 4"),
                ocr_text(general, "--psm 6"),
                ocr_text(red_ink, "--psm 6"),
            ])
            name, roll = extract_name_roll(text)
            student["name"] = name
            student["roll"] = roll
            student["raw_text"] = text[:2000]
            match = re.search(
                r"(?:Total Marks Obtained|Marks Obtained)[:\s]*(\d{1,3}(?:\.\d)?)",
                text,
                re.I,
            )
            if match:
                student["total_obtained"] = float(match.group(1))
            student["status"] = "partial_ocr" if (name or roll) else "manual"
    except Exception as error:
        student["status"] = "error"
        student["raw_text"] = str(error)
    return calc_totals(student)


def create_excel(students):
    workbook = Workbook()
    header_font = Font(name="Arial", bold=True, color="FFFFFF", size=11)
    header_fill = PatternFill("solid", fgColor="1F4E79")
    green_fill = PatternFill("solid", fgColor="D5F5E3")
    grand_fill = PatternFill("solid", fgColor="F5B7B1")
    yellow_fill = PatternFill("solid", fgColor="FCF3CF")
    orange_fill = PatternFill("solid", fgColor="FDEBD0")
    thin = Border(
        left=Side(style="thin"), right=Side(style="thin"),
        top=Side(style="thin"), bottom=Side(style="thin"),
    )
    center = Alignment(horizontal="center", vertical="center")
    summary = workbook.active
    summary.title = "Summary"
    headers = [
        "S.No", "Student Name", "Roll Number", "Grand Total",
        "Sheet Total (if written)", "Status", "Filename",
    ]
    for column, header in enumerate(headers, 1):
        cell = summary.cell(row=1, column=column, value=header)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = center
        cell.border = thin
    for index, student in enumerate(students, 1):
        row = index + 1
        summary.cell(row=row, column=1, value=index).border = thin
        summary.cell(row=row, column=2, value=student.get("name", "")).border = thin
        summary.cell(row=row, column=3, value=student.get("roll", "")).border = thin
        total_cell = summary.cell(row=row, column=4, value=student.get("grand_total", 0))
        total_cell.fill = grand_fill
        total_cell.border = thin
        total_cell.alignment = center
        total_cell.font = Font(bold=True)
        sheet_total_cell = summary.cell(row=row, column=5, value=student.get("total_obtained"))
        sheet_total_cell.border = thin
        sheet_total_cell.alignment = center
        if student.get("total_obtained") is not None:
            sheet_total_cell.fill = orange_fill
        summary.cell(row=row, column=6, value=student.get("status", "")).border = thin
        summary.cell(row=row, column=7, value=student.get("filename", "")).border = thin
    for column, width in zip("ABCDEFG", [6, 20, 18, 12, 18, 14, 28]):
        summary.column_dimensions[column].width = width
    flat = workbook.create_sheet("Student Marks (Flat)")
    flat_headers = ["S.No", "Student Name", "Roll Number"]
    for q in range(1, 11):
        for p in "abcdefghij":
            flat_headers.append(f"{q}({p})")
        flat_headers.append(f"Q{q} Total")
    flat_headers += ["Grand Total", "Sheet Total Written"]
    for column, header in enumerate(flat_headers, 1):
        cell = flat.cell(row=1, column=column, value=header)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = center
        cell.border = thin
    for index, student in enumerate(students, 1):
        row = index + 1
        column = 1
        flat.cell(row=row, column=column, value=index).border = thin
        column += 1
        flat.cell(row=row, column=column, value=student.get("name", "")).border = thin
        column += 1
        flat.cell(row=row, column=column, value=student.get("roll", "")).border = thin
        column += 1
        for q in range(1, 11):
            part_start = column
            has_parts = False
            for p in "abcdefghij":
                value = student.get(f"q{q}{p}")
                cell = flat.cell(row=row, column=column, value=value if value is not None else "")
                cell.border = thin
                cell.alignment = center
                if value is not None:
                    cell.fill = yellow_fill
                    has_parts = True
                column += 1
            if has_parts:
                cell = flat.cell(
                    row=row, column=column,
                    value=f"=SUM({get_column_letter(part_start)}{row}:{get_column_letter(column - 1)}{row})",
                )
            else:
                question_total = student.get(f"q{q}_total")
                cell = flat.cell(
                    row=row, column=column,
                    value=question_total if question_total not in (None, 0) else "",
                )
            cell.fill = green_fill
            cell.border = thin
            cell.alignment = center
            column += 1
        total_columns = []
        current_column = 4
        for _ in range(10):
            total_columns.append(get_column_letter(current_column + 10))
            current_column += 11
        grand_cell = flat.cell(
            row=row, column=column,
            value="=" + "+".join(f"{col}{row}" for col in total_columns),
        )
        grand_cell.fill = grand_fill
        grand_cell.border = thin
        grand_cell.alignment = center
        grand_cell.font = Font(bold=True)
        column += 1
        sheet_total_cell = flat.cell(row=row, column=column, value=student.get("total_obtained"))
        sheet_total_cell.border = thin
        sheet_total_cell.alignment = center
        if student.get("total_obtained") is not None:
            sheet_total_cell.fill = orange_fill
    flat.column_dimensions["A"].width = 6
    flat.column_dimensions["B"].width = 18
    flat.column_dimensions["C"].width = 16
    for column in range(4, len(flat_headers) + 1):
        flat.column_dimensions[get_column_letter(column)].width = 7
    flat.freeze_panes = "A2"
    detailed = workbook.create_sheet("Detailed Marks (Q-wise)")
    detailed["A1"] = (
        "One row per question · Yellow = part marks · Green = Q total · "
        "Supports half marks & total-only questions"
    )
    detailed["A1"].font = Font(bold=True, size=11, color="1F4E79")
    row = 3
    part_headers = ["Q.No", "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "Q Total"]
    for student in students:
        detailed.merge_cells(start_row=row, start_column=1, end_row=row, end_column=12)
        student_cell = detailed.cell(
            row=row, column=1,
            value=(
                f"Student: {student.get('name', '')} | Roll: {student.get('roll', '')} | "
                f"File: {student.get('filename', '')}"
            ),
        )
        student_cell.font = Font(bold=True, color="FFFFFF")
        student_cell.fill = PatternFill("solid", fgColor="2E86AB")
        row += 1
        for column, header in enumerate(part_headers, 1):
            cell = detailed.cell(row=row, column=column, value=header)
            cell.font = header_font
            cell.fill = header_fill
            cell.alignment = center
            cell.border = thin
        row += 1
        first_question_row = row
        for q in range(1, 11):
            question_cell = detailed.cell(row=row, column=1, value=q)
            question_cell.border = thin
            question_cell.alignment = center
            question_cell.font = Font(bold=True)
            has_parts = False
            for part_index, part in enumerate("abcdefghij", 2):
                value = student.get(f"q{q}{part}")
                cell = detailed.cell(
                    row=row, column=part_index,
                    value=value if value is not None else "",
                )
                cell.border = thin
                cell.alignment = center
                if value is not None:
                    cell.fill = yellow_fill
                    has_parts = True
            if has_parts:
                total_cell = detailed.cell(row=row, column=12, value=f"=SUM(B{row}:K{row})")
            else:
                question_total = student.get(f"q{q}_total")
                total_cell = detailed.cell(
                    row=row, column=12,
                    value=question_total if question_total not in (None, 0) else "",
                )
            total_cell.fill = green_fill
            total_cell.border = thin
            total_cell.alignment = center
            row += 1
        detailed.merge_cells(start_row=row, start_column=1, end_row=row, end_column=11)
        grand_label = detailed.cell(row=row, column=1, value="GRAND TOTAL")
        grand_label.font = Font(bold=True)
        grand_label.alignment = Alignment(horizontal="right")
        grand_label.fill = grand_fill
        grand_label.border = thin
        grand_cell = detailed.cell(
            row=row, column=12,
            value=f"=SUM(L{first_question_row}:L{row - 1})",
        )
        grand_cell.font = Font(bold=True, size=12)
        grand_cell.fill = grand_fill
        grand_cell.border = thin
        grand_cell.alignment = center
        row += 1
        if student.get("total_obtained") is not None:
            detailed.cell(
                row=row, column=1,
                value=(
                    "Total Marks Obtained (as written on sheet): "
                    f"{student['total_obtained']}"
                ),
            ).fill = orange_fill
        row += 2
    detailed.column_dimensions["A"].width = 10
    for column in range(2, 12):
        detailed.column_dimensions[get_column_letter(column)].width = 6
    detailed.column_dimensions["L"].width = 10
    info = workbook.create_sheet("Info")
    info["A1"] = "Faculty Marks Capture"
    info["A2"] = f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}"
    info["A3"] = f"Students: {len(students)}"
    info["A5"] = (
        "Supports: part marks (a–j), question totals only, half marks (0.5), "
        "sheet total written"
    )
    info["A6"] = (
        "Yellow = part marks | Green = Q total | Red = Grand Total | "
        "Orange = total written on sheet"
    )
    buffer = io.BytesIO()
    workbook.save(buffer)
    buffer.seek(0)
    return buffer.getvalue()


with st.sidebar:
    st.title("📷 Faculty Marks Capture")
    st.markdown("---")
    st.markdown(
        """
**Supports**
- Part marks: Q1 a, b, c …
- **Question totals only**
- **Half marks**: 0.5 / ½
- Total Marks Obtained written on sheet

**How to use**
1. Upload cover photos or PDFs
2. Process
3. Verify and correct marks beside the photo
4. Download Excel
        """
    )
    st.markdown("---")
    if GEMINI_API_KEY:
        st.success("Gemini Vision OCR enabled")
    else:
        st.warning(
            "Add `GEMINI_API_KEY` in Streamlit secrets to enable AI OCR. "
            "The app will use Tesseract fallback otherwise."
        )
    st.info(
        "Half marks: type **0.5**.  \n"
        "Total-only question: leave parts blank and fill **Q Total**."
    )


st.title("Faculty Marks Capture – Mobile Photo Friendly")
st.caption(
    "Gemini Vision OCR · Part marks · Question totals · Half marks (0.5) · "
    "Sheet total · Side-by-side entry"
)

uploaded_files = st.file_uploader(
    "Upload cover-page photos (JPG/PNG) or PDF",
    type=["jpg", "jpeg", "png", "webp", "pdf"],
    accept_multiple_files=True,
)


def expand_files(files):
    pages = []
    for uploaded_file in files:
        data = uploaded_file.read()
        filename = uploaded_file.name
        if filename.lower().endswith(".pdf"):
            try:
                from pdf2image import convert_from_bytes
                pdf_pages = convert_from_bytes(data, dpi=200)
                for page_number, page in enumerate(pdf_pages, 1):
                    buffer = io.BytesIO()
                    page.convert("RGB").save(buffer, format="JPEG", quality=90)
                    pages.append((buffer.getvalue(), f"{filename} – page {page_number}"))
            except Exception as error:
                st.error(f"PDF error ({filename}): {error}")
        else:
            pages.append((data, filename))
    return pages


if uploaded_files:
    st.success(f"{len(uploaded_files)} file(s) selected")
    if st.button("🚀 Process photos", type="primary", use_container_width=True):
        pages = expand_files(uploaded_files)
        if len(pages) > 70:
            st.error("Maximum 70 pages.")
        else:
            results = []
            progress = st.progress(0, text="Starting…")
            for index, (data, filename) in enumerate(pages):
                progress.progress(
                    index / max(len(pages), 1),
                    text=f"{index + 1}/{len(pages)}: {filename}",
                )
                result = process_image(data, filename)
                result["_image_bytes"] = data
                results.append(result)
            progress.progress(1.0, text="Done")
            st.session_state.results = results
            st.session_state.processed = True
            st.session_state.current_idx = 0
            st.rerun()


if st.session_state.processed and st.session_state.results:
    results = st.session_state.results
    total_students = len(results)
    index = max(0, min(st.session_state.current_idx, total_students - 1))
    st.session_state.current_idx = index
    student = results[index]
    st.markdown("---")
    st.subheader(f"Student {index + 1} of {total_students}")
    navigation_1, navigation_2, navigation_3 = st.columns([1, 2, 1])
    with navigation_1:
        if st.button("← Previous", disabled=index == 0, use_container_width=True):
            st.session_state.current_idx = index - 1
            st.rerun()
    with navigation_3:
        if st.button("Next →", disabled=index >= total_students - 1, use_container_width=True):
            st.session_state.current_idx = index + 1
            st.rerun()
    with navigation_2:
        st.markdown(
            f"**File:** `{student.get('filename', '')}` · "
            f"Status: `{student.get('status', '')}`"
        )
    left, right = st.columns([1.1, 1])
    with left:
        st.markdown("**Photo – check marks here**")
        if student.get("_image_bytes"):
            try:
                st.image(
                    Image.open(io.BytesIO(student["_image_bytes"])),
                    use_container_width=True,
                )
            except Exception:
                st.warning("Could not display image")
    with right:
        st.markdown("**Enter / correct**")
        name = st.text_input(
            "Student Name", value=student.get("name") or "", key=f"name_{index}"
        )
        roll = st.text_input(
            "Roll Number", value=student.get("roll") or "", key=f"roll_{index}"
        )
        st.markdown(
            "**Marks** — use parts **or** Q Total "
            "(leave parts blank if only total is written)"
        )
        st.caption(
            "Half marks: enter **0.5**. "
            "For total-only sheets, fill only **Q Total**."
        )
        header_columns = st.columns([0.7] + [1] * 5 + [1.2])
        header_columns[0].markdown("**Q**")
        for part_index, part in enumerate("abcde"):
            header_columns[part_index + 1].markdown(f"**{part}**")
        header_columns[6].markdown("**Q Total**")
        new_parts = {}
        new_question_totals = {}
        for q in range(1, 11):
            columns = st.columns([0.7] + [1] * 5 + [1.2])
            columns[0].markdown(f"**{q}**")
            for part_index, part in enumerate("abcde"):
                key = f"q{q}{part}"
                existing_value = student.get(key)
                value = columns[part_index + 1].number_input(
                    f"{q}{part}",
                    min_value=0.0,
                    max_value=20.0,
                    value=float(existing_value or 0),
                    step=0.5,
                    key=f"mark_{index}_{q}{part}",
                    label_visibility="collapsed",
                )
                if existing_value is None and value == 0:
                    new_parts[key] = None
                else:
                    new_parts[key] = value
            has_parts = any(
                (new_parts.get(f"q{q}{part}") or 0) > 0 for part in "abcde"
            )
            if has_parts:
                calculated_total = sum(
                    float(new_parts.get(f"q{q}{part}") or 0) for part in "abcde"
                )
                columns[6].number_input(
                    f"qt_display_{q}",
                    value=float(calculated_total),
                    step=0.5,
                    key=f"qt_display_{index}_{q}",
                    label_visibility="collapsed",
                    disabled=True,
                )
                new_question_totals[q] = calculated_total
            else:
                existing_total = student.get(f"q{q}_total")
                entered_total = columns[6].number_input(
                    f"qt{q}",
                    min_value=0.0,
                    max_value=50.0,
                    value=float(existing_total or 0),
                    step=0.5,
                    key=f"qt_{index}_{q}",
                    label_visibility="collapsed",
                )
                new_question_totals[q] = entered_total if entered_total > 0 else None
        existing_sheet_total = student.get("total_obtained")
        sheet_total = st.number_input(
            "Total Marks Obtained (as written on sheet, optional)",
            min_value=0.0,
            max_value=100.0,
            value=float(existing_sheet_total or 0),
            step=0.5,
            key=f"sheet_total_{index}",
        )
        live_total = sum(
            float(value) for value in new_question_totals.values() if value is not None
        )
        st.metric("Grand Total (auto from Q totals)", live_total)
        if st.button(
            "💾 Save this student",
            type="primary",
            use_container_width=True,
            key=f"save_{index}",
        ):
            student["name"] = name.strip()
            student["roll"] = roll.strip().upper()
            for key, value in new_parts.items():
                student[key] = value
            for q, value in new_question_totals.items():
                has_parts = any(
                    student.get(f"q{q}{part}") is not None for part in "abcdefghij"
                )
                if not has_parts:
                    student[f"q{q}_total"] = value
            student["total_obtained"] = sheet_total if sheet_total > 0 else None
            student = calc_totals(student)
            student["status"] = "saved"
            results[index] = student
            st.session_state.results = results
            st.success(
                f"Saved **{student['name'] or 'student'}** — "
                f"Total **{student['grand_total']}**"
            )
            if index < total_students - 1:
                st.session_state.current_idx = index + 1
            st.rerun()
    st.markdown("---")
    st.subheader("All students")
    overview_rows = []
    for position, result in enumerate(results, 1):
        overview_rows.append({
            "#": position,
            "Name": result.get("name", ""),
            "Roll": result.get("roll", ""),
            "Grand Total": result.get("grand_total", 0),
            "Sheet Total": result.get("total_obtained"),
            "Status": result.get("status", ""),
        })
    st.dataframe(
        pd.DataFrame(overview_rows), use_container_width=True, hide_index=True
    )
    export_students = []
    for result in results:
        export_student = {
            key: value for key, value in result.items()
            if key not in ("_image_bytes", "raw_text")
        }
        export_students.append(calc_totals(export_student))
    st.download_button(
        "📥 Download Excel",
        data=create_excel(export_students),
        file_name=f"Marks_{datetime.now().strftime('%Y%m%d_%H%M')}.xlsx",
        mime=(
            "application/vnd.openxmlformats-officedocument."
            "spreadsheetml.sheet"
        ),
        type="primary",
        use_container_width=True,
    )
    if st.button("🔄 Clear all & start over"):
        st.session_state.results = []
        st.session_state.processed = False
        st.session_state.current_idx = 0
        st.rerun()
else:
    st.info("Upload cover-page photos, then click **Process photos**.")

st.markdown("---")
st.caption(
    "Gemini Vision OCR + Tesseract fallback · Part marks + Q totals + "
    "half marks (0.5) · Photo side-by-side · Excel formulas · "
    "Always verify OCR output against the original photo"
)
