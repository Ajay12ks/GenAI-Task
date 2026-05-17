"""
formatter.py
------------
Converts raw analysis results (scalars, Series, DataFrames)
into clean, readable markdown for the Gradio UI.
"""

import pandas as pd
import numpy as np


def format_result(result, result_type: str, question: str) -> str:
    """Format the analysis result into clean markdown text for display."""
    if result_type == "error":
        return f"❌ {result}"
    if result_type == "text":
        return f"💬 {result}"
    if result_type == "scalar":
        return _format_scalar(result, question)
    if result_type == "series":
        return _format_series(result, question)
    if result_type == "dataframe":
        return _format_dataframe(result, question)
    return str(result)


def _format_scalar(value, question: str) -> str:
    """Format a single scalar answer."""
    if isinstance(value, float):
        formatted = f"{value:,.2f}"
    elif isinstance(value, int):
        formatted = f"{value:,}"
    else:
        formatted = str(value)

    question_lower = question.lower()
    if any(w in question_lower for w in ["revenue", "sales", "profit", "price", "cost"]):
        icon = "💰"
    elif any(w in question_lower for w in ["highest", "maximum", "most", "top", "best"]):
        icon = "🏆"
    elif any(w in question_lower for w in ["lowest", "minimum", "least"]):
        icon = "📉"
    elif any(w in question_lower for w in ["average", "mean", "median"]):
        icon = "📊"
    elif any(w in question_lower for w in ["count", "how many", "number"]):
        icon = "🔢"
    else:
        icon = "✅"

    return f"{icon} **Answer:** `{formatted}`"


def _format_series(series: pd.Series, question: str) -> str:
    """Format a pandas Series as a readable markdown table."""
    if series.empty:
        return "📭 The query returned no results."

    lines = [f"📊 **{len(series)} results**\n"]
    display_series = series.head(20) if len(series) > 20 else series
    truncated = len(series) > 20

    lines.append("| # | Label | Value |")
    lines.append("|---|-------|-------|")

    for i, (label, val) in enumerate(display_series.items(), start=1):
        if isinstance(val, float):
            val_str = f"{val:,.2f}"
        elif isinstance(val, (int, np.integer)):
            val_str = f"{int(val):,}"
        else:
            val_str = str(val)
        label_str = str(label)[:40]
        lines.append(f"| {i} | {label_str} | {val_str} |")

    if truncated:
        lines.append(f"\n*Showing top 20 of {len(series):,} results*")

    return "\n".join(lines)


def _format_dataframe(df: pd.DataFrame, question: str) -> str:
    """Format a pandas DataFrame as a readable markdown table."""
    if df.empty:
        return "📭 The query returned no results (empty DataFrame)."

    lines = [f"📋 **{len(df):,} rows × {len(df.columns)} columns**\n"]
    display_df = df.head(50) if len(df) > 50 else df
    truncated = len(df) > 50

    header = "| " + " | ".join(str(col)[:20] for col in display_df.columns) + " |"
    separator = "|" + "|".join(["---"] * len(display_df.columns)) + "|"
    lines.append(header)
    lines.append(separator)

    for _, row in display_df.iterrows():
        row_cells = []
        for val in row:
            if isinstance(val, float):
                cell = f"{val:,.2f}"
            elif isinstance(val, (int, np.integer)):
                cell = f"{int(val):,}"
            elif pd.isna(val):
                cell = "—"
            else:
                cell = str(val)[:30]
            row_cells.append(cell)
        lines.append("| " + " | ".join(row_cells) + " |")

    if truncated:
        lines.append(f"\n*Showing first 50 of {len(df):,} rows*")

    return "\n".join(lines)


def format_code_block(code: str) -> str:
    """Wrap generated code in a markdown code block for display."""
    if not code:
        return "*No code was generated.*"
    return f"```python\n{code}\n```"