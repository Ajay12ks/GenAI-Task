"""
analyst.py
----------
The brain of the app. NL question → Gemini code → sandboxed exec → result.
"""

import pandas as pd
import numpy as np
import traceback

from core.data_loader import generate_schema
from core.llm_engine import generate_code
from utils.error_handler import LLMError

FORBIDDEN_PATTERNS = [
    "import os", "import sys", "import subprocess",
    "import shutil", "import socket", "__import__",
    "open(", "eval(",
]


def run_analysis(df: pd.DataFrame, question: str) -> dict:
    """
    Main entry point. Returns a dict with:
      - result:      The answer (scalar, Series, DataFrame, or string)
      - code:        The Python code Gemini generated
      - result_type: 'scalar' | 'series' | 'dataframe' | 'text' | 'error'
      - error:       Error message string or None
    """
    if df is None:
        return _error_result("No data loaded. Please upload a CSV file first.", code="")

    if not question or not question.strip():
        return _error_result("Please enter a question.", code="")

    question = question.strip()

    try:
        schema = generate_schema(df)
    except Exception as e:
        return _error_result(f"Failed to read DataFrame schema: {e}", code="")

    try:
        code = generate_code(schema=schema, question=question)
    except LLMError as e:
        return _error_result(str(e), code="")
    except Exception as e:
        return _error_result(f"Unexpected error calling Gemini API: {e}", code="")

    safety_error = _check_code_safety(code)
    if safety_error:
        return _error_result(safety_error, code=code)

    result, exec_error = _safe_exec(code, df)

    if exec_error:
        # Try once more with error feedback
        correction = _retry_with_error_feedback(df, schema, question, code, exec_error)
        if correction:
            return correction
        return _error_result(
            f"Generated code had an error:\n{exec_error}\n\nGenerated code:\n{code}",
            code=code,
        )

    return {
        "result": result,
        "code": code,
        "result_type": _classify_result(result),
        "error": None,
    }


def _safe_exec(code: str, df: pd.DataFrame):
    """
    Execute generated code in a restricted namespace.
    Only df, pd, and np are available — no builtins.
    Returns (result, error_message).
    """
    namespace = {
        "df": df.copy(),
        "pd": pd,
        "np": np,
    }

    try:
        exec(code, {"__builtins__": {}}, namespace)

        if "result" not in namespace:
            return None, (
                "The generated code didn't produce a `result` variable. "
                "Try rephrasing your question."
            )

        result = namespace["result"]

        # Convert numpy scalars to Python native types
        if isinstance(result, np.integer):
            result = int(result)
        elif isinstance(result, np.floating):
            result = float(result)

        return result, None

    except Exception:
        error_trace = traceback.format_exc()
        lines = [l.strip() for l in error_trace.strip().split("\n") if l.strip()]
        short_error = lines[-1] if lines else "Unknown execution error"
        return None, short_error


def _retry_with_error_feedback(df, schema, original_question, bad_code, error_msg):
    """Send error feedback to Gemini for a self-correction attempt."""
    correction_question = (
        f"The following code was generated for: '{original_question}'\n\n"
        f"CODE:\n{bad_code}\n\n"
        f"ERROR:\n{error_msg}\n\n"
        "Fix the code. Return only corrected Python, assign to `result`."
    )
    try:
        corrected_code = generate_code(schema=schema, question=correction_question)
        if _check_code_safety(corrected_code):
            return None
        result, exec_error = _safe_exec(corrected_code, df)
        if exec_error or result is None:
            return None
        return {
            "result": result,
            "code": f"# Auto-corrected:\n{corrected_code}",
            "result_type": _classify_result(result),
            "error": None,
        }
    except Exception:
        return None


def _check_code_safety(code: str):
    for pattern in FORBIDDEN_PATTERNS:
        if pattern in code:
            return (
                f"Generated code contained a forbidden pattern: '{pattern}'. "
                "Blocked for security. Please rephrase your question."
            )
    return None


def _classify_result(result) -> str:
    if result is None:
        return "error"
    if isinstance(result, pd.DataFrame):
        return "dataframe"
    if isinstance(result, pd.Series):
        return "series"
    if isinstance(result, str):
        return "text"
    return "scalar"


def _error_result(message: str, code: str) -> dict:
    return {
        "result": message,
        "code": code,
        "result_type": "error",
        "error": message,
    }
