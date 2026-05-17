"""
error_handler.py
----------------
Custom exception classes and user-friendly error formatting.
"""


class DataLoadError(Exception):
    """Raised when a CSV file cannot be loaded or is invalid."""
    pass


class LLMError(Exception):
    """Raised when the Gemini API fails or returns an unusable response."""
    pass


class AnalysisError(Exception):
    """Raised when code execution fails after all retry attempts."""
    pass


def format_error_for_ui(error: Exception) -> str:
    """
    Convert any exception into a friendly, actionable message for the UI.
    Users should never see a raw Python traceback.
    """
    if isinstance(error, DataLoadError):
        return (
            f"⚠️ **Data Loading Error**\n\n"
            f"{str(error)}\n\n"
            f"**Tips:**\n"
            f"- Make sure the file is a valid CSV\n"
            f"- Check that the file isn't empty\n"
            f"- Try saving it as UTF-8 encoded CSV from Excel"
        )

    elif isinstance(error, LLMError):
        return (
            f"🔑 **API / Configuration Error**\n\n"
            f"{str(error)}"
        )

    elif isinstance(error, AnalysisError):
        return (
            f"🧮 **Analysis Error**\n\n"
            f"{str(error)}\n\n"
            f"**Tips:**\n"
            f"- Try rephrasing your question\n"
            f"- Make sure column names you mention exist in the data\n"
            f"- Check the Dataset Info panel for actual column names"
        )

    else:
        error_type = type(error).__name__
        return (
            f"❌ **Unexpected Error** ({error_type})\n\n"
            f"{str(error)}\n\n"
            f"If this keeps happening, please check your setup and try again."
        )


def validate_question(question: str):
    """
    Validate the user's question before sending to the LLM.
    Returns an error message string if invalid, None if valid.
    """
    if not question or not question.strip():
        return "Please enter a question."
    if len(question.strip()) < 5:
        return "Question is too short. Please ask a more specific question."
    if len(question) > 500:
        return "Question is too long (max 500 characters). Please keep it concise."
    return None