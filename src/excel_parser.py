from __future__ import annotations

import io

import pandas as pd
from tabulate import tabulate

from .pdf_parser import PageData, TextBlock


def is_excel_file(filename: str) -> bool:
    return filename.lower().endswith((".xlsx", ".xls", ".csv"))


def _df_to_markdown(df: pd.DataFrame) -> str:
    # Replace NaN with empty string for clean Markdown output
    df = df.fillna("")
    # Convert all values to string to avoid type issues in tabulate
    df = df.astype(str).replace("nan", "").replace("<NA>", "")
    return tabulate(df, headers="keys", tablefmt="pipe", showindex=False)


def _sheet_to_page(df: pd.DataFrame, sheet_name: str, page_num: int) -> PageData:
    # Drop entirely empty rows and columns
    df = df.dropna(how="all").dropna(axis=1, how="all")

    if df.empty:
        return PageData(
            page_num=page_num,
            page_width=0,
            page_height=0,
            text_blocks=[],
            tables_md=[],
            raw_text="",
            is_irrelevant=True,
        )

    md = _df_to_markdown(df)
    rows, cols = df.shape

    # Add sheet name as a heading so the LLM knows which sheet it is
    content_md = f"## {sheet_name}\n\n{md}"

    return PageData(
        page_num=page_num,
        page_width=float(cols),
        page_height=float(rows),
        text_blocks=[],          # no spatial blocks — all content is tabular
        tables_md=[content_md],
        raw_text="",
        is_irrelevant=False,
    )


def parse_excel(file_bytes: bytes, filename: str) -> list[PageData]:
    """
    Parse an Excel (.xlsx/.xls) or CSV file into a list of PageData.
    Each sheet/tab becomes one PageData; tabular content goes into tables_md.
    """
    ext = filename.lower().rsplit(".", 1)[-1]

    if ext == "csv":
        try:
            df = pd.read_csv(io.BytesIO(file_bytes), encoding="utf-8")
        except UnicodeDecodeError:
            df = pd.read_csv(io.BytesIO(file_bytes), encoding="latin-1")
        sheet_name = filename.rsplit(".", 1)[0]
        return [_sheet_to_page(df, sheet_name, 1)]

    # Excel — read all sheets
    sheets: dict[str, pd.DataFrame] = pd.read_excel(
        io.BytesIO(file_bytes),
        sheet_name=None,
        engine="openpyxl" if ext == "xlsx" else None,
    )

    pages: list[PageData] = []
    for idx, (name, df) in enumerate(sheets.items(), start=1):
        pages.append(_sheet_to_page(df, name, idx))

    return pages
