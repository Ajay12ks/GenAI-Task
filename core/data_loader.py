"""
data_loader.py
--------------
Handles all CSV loading, validation, and schema generation.
The schema string is injected into every LLM prompt so Gemini
understands the data structure before writing code.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from utils.error_handler import DataLoadError


def load_csv(file_path: str) -> pd.DataFrame:
    """
    Load a CSV file into a pandas DataFrame.
    Tries multiple encodings to handle real-world CSV files gracefully.
    """
    if file_path is None:
        raise DataLoadError("No file provided. Please upload a CSV file.")

    path = Path(file_path)

    if not path.exists():
        raise DataLoadError(f"File not found: {file_path}")

    if path.suffix.lower() not in [".csv", ".tsv"]:
        raise DataLoadError(
            f"Unsupported file type: '{path.suffix}'. Please upload a .csv file."
        )

    encodings = ["utf-8", "latin-1", "cp1252", "utf-8-sig"]
    df = None
    last_error = None

    for encoding in encodings:
        try:
            sep = "\t" if path.suffix.lower() == ".tsv" else ","
            df = pd.read_csv(file_path, encoding=encoding, sep=sep)
            break
        except UnicodeDecodeError as e:
            last_error = e
            continue
        except Exception as e:
            raise DataLoadError(f"Failed to parse CSV: {str(e)}")

    if df is None:
        raise DataLoadError(
            f"Could not decode the file with any known encoding. Last error: {last_error}"
        )

    if df.empty:
        raise DataLoadError("The uploaded CSV file is empty.")

    if len(df.columns) < 2:
        raise DataLoadError(
            "The CSV has fewer than 2 columns. Please upload a proper dataset."
        )

    df.columns = df.columns.str.strip()
    df = _auto_parse_dates(df)
    return df


def _auto_parse_dates(df: pd.DataFrame) -> pd.DataFrame:
    """Automatically detect and convert date-like columns to datetime."""
    date_keywords = ["date", "time", "month", "year", "day", "period", "order_date"]
    for col in df.columns:
        if any(keyword in col.lower() for keyword in date_keywords):
            try:
                df[col] = pd.to_datetime(df[col], infer_format=True, errors="coerce")
            except Exception:
                pass
    return df


def generate_schema(df: pd.DataFrame) -> str:
    """
    Generate a human+LLM-readable schema description of the DataFrame.
    This string is injected into every prompt so Gemini knows the data structure.
    """
    lines = []
    lines.append(f"Shape: {df.shape[0]:,} rows × {df.shape[1]} columns")
    lines.append("Columns:")

    for col in df.columns:
        dtype = str(df[col].dtype)
        null_count = df[col].isnull().sum()
        null_info = f"{null_count} nulls" if null_count > 0 else "No nulls"

        if df[col].dtype == object:
            unique = df[col].nunique()
            lines.append(
                f"  - {col:<25}: {dtype:<15} | {null_info} | {unique} unique values"
            )
        elif "datetime" in dtype:
            min_date = df[col].min()
            max_date = df[col].max()
            lines.append(
                f"  - {col:<25}: {dtype:<15} | {null_info} | Range: {min_date} → {max_date}"
            )
        else:
            col_min = df[col].min()
            col_max = df[col].max()
            lines.append(
                f"  - {col:<25}: {dtype:<15} | {null_info} | Range: {col_min} → {col_max}"
            )

    lines.append("\nSample data (first 3 rows):")
    try:
        sample = df.head(3).to_string(index=False, max_cols=10)
        lines.append(sample)
    except Exception:
        lines.append("(Could not generate sample)")

    return "\n".join(lines)


def get_column_summary(df: pd.DataFrame) -> str:
    """Generate a short human-readable summary for the UI sidebar."""
    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
    categorical_cols = df.select_dtypes(include="object").columns.tolist()
    date_cols = df.select_dtypes(include=["datetime64"]).columns.tolist()

    lines = [
        f"📊 **{df.shape[0]:,} rows × {df.shape[1]} columns**",
        "",
        f"🔢 Numeric ({len(numeric_cols)}): {', '.join(numeric_cols) or 'None'}",
        f"🔤 Text ({len(categorical_cols)}): {', '.join(categorical_cols) or 'None'}",
        f"📅 Date ({len(date_cols)}): {', '.join(date_cols) or 'None'}",
        "",
        f"🕳️ Missing values: {df.isnull().sum().sum():,} total",
    ]
    return "\n".join(lines)