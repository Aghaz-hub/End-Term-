"""
Faculty Marks Capture - Mobile Photo Friendly
==============================================
- Upload phone photos or PDFs of answer-sheet cover pages
- Gemini Vision OCR (configurable model fallback chain) + Tesseract fallback
- Side-by-side photo + marks entry
- Supports part marks (a-j), question totals, half marks
- Excel export with auto-sum formulas
"""

import io
import os
import re
import json
from datetime import datetime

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

for _k, _v in {"results": [], "processed": False, "current_idx": 0}.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v


def get_secret(name, default=""):
    try:
        return st.secrets.get(name, os.getenv(name, default))
    except Exception:
        return os.getenv(name, default)


GEMINI_API_KEY = get_secret("GEMINI_API_KEY")
GEMINI_MODELS = [
    m.strip()
    for m in str(
        get_secret("GEMINI_MODELS", "gemini-3.8-flash,gemini-3.5-flash-lite")
    ).split(",")
    if m.strip()
]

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


# ------------------------------------------------------------------
# Image / OCR helpers
# ------------------------------------------------------------------
def enhance_red_ink(img):
    arr = np.array(img.convert("RGB")).astype(np.int16)
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    mask = ((r - g) + (r - b) > 40) & (r > 60)
    out = np.ones_like(arr) * 255
    out[mask] = 0
    result = Image.fromarray(out.astype(np.uint8)).convert("L")
    result = ImageOps.autocontrast(result, cutoff=1)
    result = result.filter(ImageFilter.MedianFilter(size=3))
    return ImageEnhance.Contrast(result).enhance(2.0)


def preprocess_general(img):
    img = ImageOps.autocontrast(img.convert("L"), cutoff=2)
    img = ImageEnhance.Contrast(img).enhance(1.8)
    return img.filter(ImageFilter.SHARPEN)


def downscale_for_vision(img, max_side=1600):
    img = ImageOps.exif_transpose(img).convert("RGB")
    w, h = img.size
    scale = max_side / max(w, h)
    if scale < 1:
        img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
    # keep colour: red/blue ink is useful for the vision model
    img = ImageOps.autocontrast(img, cutoff=1)
    return img.filter(ImageFilter.UnsharpMask(radius=1, percent=60, threshold=2))


def image_to_jpeg_bytes(img, quality=88):
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality, optimize=True)
    return buf.getvalue()


def ocr_text(img, config="--psm 6"):
    try:
        return pytesseract.image_to_string(img, config=config)
    except Exception:
        return ""


def extract_name_roll(text):
    name, roll = "", ""
    clean = text.replace("|", " ").replace("_", " ")
    for pat in [
        r"(?:Name of Candidate|Name of Student|Candidate)[:\s\.]*([A-Za-z][A-Za-z\s]{1,28})",
        r"Name[:\s\.]+([A-Za-z][A-Za-z\s]{2,28})",
    ]:
        m = re.search(pat, clean, re.I)
        if m:
            cand = re.sub(r"[^A-Za-z\s]", "", m.group(1)).strip()
            if 2 < len(cand) < 30:
                name = cand.title()
                break
    for pat in [
        r"(?:Roll\s*No|Roll\s*Number|Roll)[:\s\.]*([0-9A-Za-z]{6,18})",
        r"(2[Kk]\d{2}[A-Za-z]{2,8}\d{3,6})",
    ]:
        m = re.search(pat, clean, re.I)
        if m:
            roll = re.sub(r"\s+", "", m.group(1)).upper()
            break
    return name, roll


def parse_half(value):
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    s = str(value).strip().replace("½", "0.5").replace(" ", "")
    if "/" in s:
        try:
            a, b = s.split("/", 1)
            return float(a) / float(b)
        except Exception:
            return None
    try:
        return float(s)
    except Exception:
        return None


def gemini_vision_ocr(file_bytes):
    """Try each configured Gemini model in order. Returns (data, error_message)."""
    if not GEMINI_API_KEY:
        return {}, "No GEMINI_API_KEY configured"
    try:
        from google import genai
        from google.genai import types
    except Exception as e:
        return {}, f"google-genai not installed: {e}"

    try:
        client = genai.Client(api_key=GEMINI_API_KEY)
        prepared = downscale_for_vision(Image.open(io.BytesIO(file_bytes)))
        image_bytes = image_to_jpeg_bytes(prepared)
    except Exception as e:
        return {}, f"Image preparation failed: {e}"

    errors = []
    for model in GEMINI_MODELS:
        try:
            response = client.models.generate_content(
                model=model,
                contents=[
                    types.Content(
                        role="user",
                        parts=[
                            types.Part.from_text(text=OCR_PROMPT),
                            types.Part.from_bytes(
                                data=image_bytes, mime_type="image/jpeg"
                            ),
                        ],
                    )
                ],
                config=types.GenerateContentConfig(
                    temperature=0,
                    response_mime_type="application/json",
                ),
            )
            data = json.loads(response.text or "{}")
            if isinstance(data, list):
                data = data[0] if data else {}
            data["_model"] = model
            return data, ""
        except Exception as e:
            errors.append(f"{model}: {str(e)[:200]}")
    return {}, " | ".join(errors)


def normalize_vision_result(data, student):
    student["name"] = str(data.get("name") or "").strip()
    student["roll"] = str(data.get("roll") or "").strip().upper()
    total = data.get("total_obtained")
    student["total_obtained"] = parse_half(total) if total not in (None, "") else None

    for qd in data.get("questions") or []:
        try:
            q = int(qd.get("question"))
        except (TypeError, ValueError):
            continue
        if not 1 <= q <= 10:
            continue
        parts = qd.get("parts") or {}
        for p in "abcdefghij":
            student[f"q{q}{p}"] = parse_half(parts.get(p))
        student[f"q{q}_total"] = parse_half(qd.get("question_total"))

    student["vision_confidence"] = data.get("confidence", "low")
    student["vision_notes"] = data.get("notes", "")
    student["model_used"] = data.get("_model", "")
    return student


def empty_student(filename=""):
    d = {
        "filename": filename,
        "name": "",
        "roll": "",
        "status": "manual",
        "grand_total": 0.0,
        "total_obtained": None,
        "vision_confidence": "",
        "vision_notes": "",
        "model_used": "",
        "ocr_error": "",
    }
    for q in range(1, 11):
        for p in "abcdefghij":
            d[f"q{q}{p}"] = None
        d[f"q{q}_total"] = None
    return d


def calc_totals(s):
    grand = 0.0
    for q in range(1, 11):
        parts_sum, has_parts = 0.0, False
        for p in "abcdefghij":
            v = s.get(f"q{q}{p}")
            if v is not None:
                try:
                    parts_sum += float(v)
                    has_parts = True
                except Exception:
                    pass
        if has_parts:
            s[f"q{q}_total"] = parts_sum
            grand += parts_sum
        else:
            qt = s.get(f"q{q}_total")
            if qt is not None:
                try:
                    grand += float(qt)
                except Exception:
                    pass
            else:
                s[f"q{q}_total"] = 0
    s["grand_total"] = grand
    return s


def process_image(file_bytes, filename):
    student = empty_student(filename)
    try:
        data, err = gemini_vision_ocr(file_bytes)
        if data:
            student = normalize_vision_result(data, student)
            student["status"] = (
                "vision_ocr"
                if student["vision_confidence"] in ("high", "medium")
                else "vision_review"
            )
        else:
            student["ocr_error"] = err
            img = Image.open(io.BytesIO(file_bytes)).convert("RGB")
            full_p = preprocess_general(img)
            red_p = enhance_red_ink(img)
            text = "\n".join([
                ocr_text(full_p, "--psm 4"),
                ocr_text(full_p, "--psm 6"),
                ocr_text(red_p, "--psm 6"),
            ])
            name, roll = extract_name_roll(text)
            student["name"], student["roll"] = name, roll
            student["raw_text"] = text[:2000]
            m = re.search(
                r"(?:Total Marks Obtained|Marks Obtained)[:\s]*(\d{1,3}(?:\.\d)?)",
                text,
                re.I,
            )
            if m:
                student["total_obtained"] = float(m.group(1))
            student["status"] = "partial_ocr" if (name or roll) else "manual"
    except Exception as e:
        student["status"] = "error"
        student["raw_text"] = str(e)
    return calc_totals(student)


# ------------------------------------------------------------------
# Excel
# ------------------------------------------------------------------
def create_excel(students):
    wb = Workbook()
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

    ws = wb.active
    ws.title = "Summary"
    for c, h in enumerate(
        ["S.No", "Student Name", "Roll Number", "Grand Total",
         "Sheet Total (if written)", "Status", "Filename"], 1):
        cell = ws.cell(row=1, column=c, value=h)
        cell.font, cell.fill, cell.alignment, cell.border = header_font, header_fill, center, thin
    for i, s in enumerate(students, 1):
        r = i + 1
        ws.cell(row=r, column=1, value=i).border = thin
        ws.cell(row=r, column=2, value=s.get("name", "")).border = thin
        ws.cell(row=r, column=3, value=s.get("roll", "")).border = thin
        cell = ws.cell(row=r, column=4, value=s.get("grand_total", 0))
        cell.fill, cell.border, cell.alignment, cell.font = grand_fill, thin, center, Font(bold=True)
        cell = ws.cell(row=r, column=5, value=s.get("total_obtained"))
        cell.border, cell.alignment = thin, center
        if s.get("total_obtained") is not None:
            cell.fill = orange_fill
        ws.cell(row=r, column=6, value=s.get("status", "")).border = thin
        ws.cell(row=r, column=7, value=s.get("filename", "")).border = thin
    for col, w in zip("ABCDEFG", [6, 20, 18, 12, 18, 14, 28]):
        ws.column_dimensions[col].width = w

    ws2 = wb.create_sheet("Student Marks (Flat)")
    flat_headers = ["S.No", "Student Name", "Roll Number"]
    for q in range(1, 11):
        flat_headers += [f"{q}({p})" for p in "abcdefghij"]
        flat_headers.append(f"Q{q} Total")
    flat_headers += ["Grand Total", "Sheet Total Written"]
    for c, h in enumerate(flat_headers, 1):
        cell = ws2.cell(row=1, column=c, value=h)
        cell.font, cell.fill, cell.alignment, cell.border = header_font, header_fill, center, thin
    for i, s in enumerate(students, 1):
        r = i + 1
        ws2.cell(row=r, column=1, value=i).border = thin
        ws2.cell(row=r, column=2, value=s.get("name", "")).border = thin
        ws2.cell(row=r, column=3, value=s.get("roll", "")).border = thin
        col = 4
        total_cols = []
        for q in range(1, 11):
            part_start, has_parts = col, False
            for p in "abcdefghij":
                val = s.get(f"q{q}{p}")
                cell = ws2.cell(row=r, column=col, value=val if val is not None else "")
                cell.border, cell.alignment = thin, center
                if val is not None:
                    cell.fill = yellow_fill
                    has_parts = True
                col += 1
            if has_parts:
                cell = ws2.cell(
                    row=r, column=col,
                    value=f"=SUM({get_column_letter(part_start)}{r}:{get_column_letter(col - 1)}{r})",
                )
            else:
                qt = s.get(f"q{q}_total")
                cell = ws2.cell(row=r, column=col, value=qt if qt not in (None, 0) else "")
            cell.fill, cell.border, cell.alignment = green_fill, thin, center
            total_cols.append(get_column_letter(col))
            col += 1
        cell = ws2.cell(
            row=r, column=col,
            value="=" + "+".join(f"{tc}{r}" for tc in total_cols),
        )
        cell.fill, cell.border, cell.alignment, cell.font = grand_fill, thin, center, Font(bold=True)
        col += 1
        cell = ws2.cell(row=r, column=col, value=s.get("total_obtained"))
        cell.border, cell.alignment = thin, center
        if s.get("total_obtained") is not None:
            cell.fill = orange_fill
    ws2.column_dimensions["A"].width = 6
    ws2.column_dimensions["B"].width = 18
    ws2.column_dimensions["C"].width = 16
    for c in range(4, len(flat_headers) + 1):
        ws2.column_dimensions[get_column_letter(c)].width = 7
    ws2.freeze_panes = "A2"

    ws3 = wb.create_sheet("Detailed Marks (Q-wise)")
    ws3["A1"] = ("One row per question · Yellow = part marks · Green = Q total · "
                 "Supports half marks & total-only questions")
    ws3["A1"].font = Font(bold=True, size=11, color="1F4E79")
    row = 3
    part_headers = ["Q.No", "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "Q Total"]
    for s in students:
        ws3.merge_cells(start_row=row, start_column=1, end_row=row, end_column=12)
        cell = ws3.cell(
            row=row, column=1,
            value=f"Student: {s.get('name', '')} | Roll: {s.get('roll', '')} | File: {s.get('filename', '')}",
        )
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="2E86AB")
        row += 1
        for c, h in enumerate(part_headers, 1):
            cell = ws3.cell(row=row, column=c, value=h)
            cell.font, cell.fill, cell.alignment, cell.border = header_font, header_fill, center, thin
        row += 1
        first_q = row
        for q in range(1, 11):
            cell = ws3.cell(row=row, column=1, value=q)
            cell.border, cell.alignment, cell.font = thin, center, Font(bold=True)
            has_parts = False
            for idx, p in enumerate("abcdefghij", 2):
                val = s.get(f"q{q}{p}")
                cell = ws3.cell(row=row, column=idx, value=val if val is not None else "")
                cell.border, cell.alignment = thin, center
                if val is not None:
                    cell.fill = yellow_fill
                    has_parts = True
            if has_parts:
                cell = ws3.cell(row=row, column=12, value=f"=SUM(B{row}:K{row})")
            else:
                qt = s.get(f"q{q}_total")
                cell = ws3.cell(row=row, column=12, value=qt if qt not in (None, 0) else "")
            cell.fill, cell.border, cell.alignment = green_fill, thin, center
            row += 1
        ws3.merge_cells(start_row=row, start_column=1, end_row=row, end_column=11)
        cell = ws3.cell(row=row, column=1, value="GRAND TOTAL")
        cell.font, cell.alignment, cell.fill, cell.border = (
            Font(bold=True), Alignment(horizontal="right"), grand_fill, thin)
        cell = ws3.cell(row=row, column=12, value=f"=SUM(L{first_q}:L{row - 1})")
        cell.font, cell.fill, cell.border, cell.alignment = Font(bold=True, size=12), grand_fill, thin, center
        row += 1
        if s.get("total_obtained") is not None:
            c = ws3.cell(
                row=row, column=1,
                value=f"Total Marks Obtained (as written on sheet): {s['total_obtained']}",
            )
            c.fill = orange_fill
        row += 2
    ws3.column_dimensions["A"].width = 10
    for c in range(2, 12):
        ws3.column_dimensions[get_column_letter(c)].width = 6
    ws3.column_dimensions["L"].width = 10

    ws4 = wb.create_sheet("Info")
    ws4["A1"] = "Faculty Marks Capture"
    ws4["A2"] = f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}"
    ws4["A3"] = f"Students: {len(students)}"
    ws4["A5"] = "Supports: part marks (a-j), question totals only, half marks (0.5), sheet total written"
    ws4["A6"] = "Yellow = part marks | Green = Q total | Red = Grand Total | Orange = total written on sheet"

    buf = io.BytesIO()
    wb.save(buf)
    buf.seek(0)
    return buf.getvalue()


# ------------------------------------------------------------------
# Sidebar
# ------------------------------------------------------------------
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
        st.caption("Models: " + ", ".join(GEMINI_MODELS))
    else:
        st.warning(
            "Add `GEMINI_API_KEY` in Streamlit secrets to enable AI OCR. "
            "Tesseract fallback is used otherwise."
        )
    st.info("Half marks: type **0.5**.  \nTotal-only question: leave parts blank, fill **Q Total**.")


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------
st.title("Faculty Marks Capture – Mobile Photo Friendly")
st.caption("Gemini Vision OCR · Part marks · Question totals · Half marks (0.5) · Side-by-side entry")

uploaded_files = st.file_uploader(
    "Upload cover-page photos (JPG/PNG) or PDF",
    type=["jpg", "jpeg", "png", "webp", "pdf"],
    accept_multiple_files=True,
)


def expand_files(files):
    pages = []
    for f in files:
        data = f.read()
        name = f.name
        if name.lower().endswith(".pdf"):
            try:
                from pdf2image import convert_from_bytes
                for i, page in enumerate(convert_from_bytes(data, dpi=200), 1):
                    buf = io.BytesIO()
                    page.convert("RGB").save(buf, format="JPEG", quality=90)
                    pages.append((buf.getvalue(), f"{name} - page {i}"))
            except Exception as e:
                st.error(f"PDF error ({name}): {e}")
        else:
            pages.append((data, name))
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
            for idx, (data, name) in enumerate(pages):
                progress.progress(idx / max(len(pages), 1), text=f"{idx + 1}/{len(pages)}: {name}")
                r = process_image(data, name)
                r["_image_bytes"] = data
                results.append(r)
            progress.progress(1.0, text="Done")
            st.session_state.results = results
            st.session_state.processed = True
            st.session_state.current_idx = 0
            st.rerun()


if st.session_state.processed and st.session_state.results:
    results = st.session_state.results
    n = len(results)
    idx = max(0, min(st.session_state.current_idx, n - 1))
    st.session_state.current_idx = idx
    s = results[idx]

    st.markdown("---")
    st.subheader(f"Student {idx + 1} of {n}")

    nav1, nav2, nav3 = st.columns([1, 2, 1])
    with nav1:
        if st.button("← Previous", disabled=(idx == 0), use_container_width=True):
            st.session_state.current_idx = idx - 1
            st.rerun()
    with nav3:
        if st.button("Next →", disabled=(idx >= n - 1), use_container_width=True):
            st.session_state.current_idx = idx + 1
            st.rerun()
    with nav2:
        st.markdown(f"**File:** `{s.get('filename', '')}` · Status: `{s.get('status', '')}`")

    if s.get("ocr_error"):
        st.warning(f"Gemini OCR unavailable, used Tesseract. Reason: {s['ocr_error']}")
    elif s.get("model_used"):
        st.caption(
            f"Read by `{s['model_used']}` · confidence: {s.get('vision_confidence', '')}"
            + (f" · {s['vision_notes']}" if s.get("vision_notes") else "")
        )

    left, right = st.columns([1.1, 1])

    with left:
        st.markdown("**Photo – check marks here**")
        if s.get("_image_bytes"):
            try:
                st.image(Image.open(io.BytesIO(s["_image_bytes"])), use_container_width=True)
            except Exception:
                st.warning("Could not display image")

    with right:
        st.markdown("**Enter / correct**")
        name = st.text_input("Student Name", value=s.get("name") or "", key=f"name_{idx}")
        roll = st.text_input("Roll Number", value=s.get("roll") or "", key=f"roll_{idx}")

        st.markdown("**Marks** — use parts **or** Q Total (leave parts 0 if only total is written)")
        st.caption("Half marks: enter **0.5**. For total-only sheets fill only **Q Total**.")

        hcols = st.columns([0.7] + [1] * 5 + [1.2])
        hcols[0].markdown("**Q**")
        for i, p in enumerate("abcde"):
            hcols[i + 1].markdown(f"**{p}**")
        hcols[6].markdown("**Q Total**")

        new_parts, new_qtot = {}, {}
        for q in range(1, 11):
            cols = st.columns([0.7] + [1] * 5 + [1.2])
            cols[0].markdown(f"**{q}**")
            for i, p in enumerate("abcde"):
                key = f"q{q}{p}"
                default = s.get(key)
                val = cols[i + 1].number_input(
                    f"{q}{p}",
                    min_value=0.0, max_value=20.0,
                    value=float(default) if default is not None else 0.0,
                    step=0.5,
                    key=f"m_{idx}_{q}{p}",
                    label_visibility="collapsed",
                )
                new_parts[key] = None if (default is None and val == 0) else val

            has_any_part = any((new_parts.get(f"q{q}{p}") or 0) > 0 for p in "abcde")
            if has_any_part:
                qt_val = sum(float(new_parts.get(f"q{q}{p}") or 0) for p in "abcde")
                cols[6].number_input(
                    f"qt{q}", value=float(qt_val), step=0.5,
                    key=f"qt_disp_{idx}_{q}",
                    label_visibility="collapsed", disabled=True,
                )
                new_qtot[q] = qt_val
            else:
                qt_default = s.get(f"q{q}_total")
                qt_in = cols[6].number_input(
                    f"qt{q}", min_value=0.0, max_value=50.0,
                    value=float(qt_default) if qt_default not in (None, 0) else 0.0,
                    step=0.5, key=f"qt_{idx}_{q}",
                    label_visibility="collapsed",
                )
                new_qtot[q] = qt_in if qt_in > 0 else None

        to_default = s.get("total_obtained")
        total_obtained = st.number_input(
            "Total Marks Obtained (as written on sheet, optional)",
            min_value=0.0, max_value=100.0,
            value=float(to_default) if to_default is not None else 0.0,
            step=0.5, key=f"to_{idx}",
        )

        live = sum(float(v) for v in new_qtot.values() if v is not None)
        st.metric("Grand Total (auto from Q totals)", live)

        if st.button("💾 Save this student", type="primary",
                     use_container_width=True, key=f"save_{idx}"):
            s["name"] = name.strip()
            s["roll"] = roll.strip().upper()
            for k, v in new_parts.items():
                s[k] = v
            for q, v in new_qtot.items():
                has_parts = any(s.get(f"q{q}{p}") is not None for p in "abcdefghij")
                if not has_parts:
                    s[f"q{q}_total"] = v
            s["total_obtained"] = total_obtained if total_obtained > 0 else None
            s = calc_totals(s)
            s["status"] = "saved"
            results[idx] = s
            st.session_state.results = results
            st.success(f"Saved **{s['name'] or 'student'}** — Total **{s['grand_total']}**")
            if idx < n - 1:
                st.session_state.current_idx = idx + 1
            st.rerun()

    st.markdown("---")
    st.subheader("All students")
    rows = [
        {
            "#": i + 1,
            "Name": r.get("name", ""),
            "Roll": r.get("roll", ""),
            "Grand Total": r.get("grand_total", 0),
            "Sheet Total": r.get("total_obtained"),
            "Status": r.get("status", ""),
        }
        for i, r in enumerate(results)
    ]
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    export_list = []
    for r in results:
        e = {k: v for k, v in r.items() if k not in ("_image_bytes", "raw_text")}
        export_list.append(calc_totals(e))

    st.download_button(
        "📥 Download Excel",
        data=create_excel(export_list),
        file_name=f"Marks_{datetime.now().strftime('%Y%m%d_%H%M')}.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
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
    "Gemini Vision OCR + Tesseract fallback · Part marks + Q totals + half marks (0.5) · "
    "Excel formulas · Always verify OCR output against the original photo"
)
