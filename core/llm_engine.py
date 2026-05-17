"""
llm_engine.py
-------------
Sets up the Gemini LLM via LangChain and exposes generate_code().
Uses modern LangChain (langchain-core) syntax — no deprecated LLMChain.
"""

import os
import time
from pathlib import Path
from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate

from utils.error_handler import LLMError

load_dotenv()

SYSTEM_PROMPT_PATH = Path(__file__).parent.parent / "prompts" / "system_prompt.txt"


def _load_system_prompt() -> str:
    if not SYSTEM_PROMPT_PATH.exists():
        raise FileNotFoundError(
            f"System prompt not found at: {SYSTEM_PROMPT_PATH}"
        )
    return SYSTEM_PROMPT_PATH.read_text(encoding="utf-8").strip()


def _get_llm() -> ChatGoogleGenerativeAI:
    """Initialize and return the Gemini LLM via LangChain."""
    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise LLMError(
            "GEMINI_API_KEY not found.\n"
            "Steps to fix:\n"
            "  1. Go to https://aistudio.google.com/app/apikey\n"
            "  2. Create a free API key\n"
            "  3. Copy .env.example to .env\n"
            "  4. Paste your key as GEMINI_API_KEY=your_key_here"
        )

    return ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=api_key,
        temperature=0,
        max_output_tokens=1024,
    )


def _strip_markdown(code: str) -> str:
    """Remove markdown code fences Gemini sometimes adds despite instructions."""
    lines = code.strip().split("\n")
    if lines and lines[0].strip().startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]
    return "\n".join(lines).strip()


def generate_code(schema: str, question: str, max_retries: int = 3) -> str:
    """
    Send the schema + question to Gemini and return executable Python code.
    Uses the modern LangChain pipe syntax: prompt | llm
    """
    system_prompt = _load_system_prompt()
    llm = _get_llm()

    # Modern LangChain syntax — PromptTemplate | LLM (no LLMChain needed)
    template = """{system_prompt}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
DATAFRAME SCHEMA (variable name: df)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
{schema}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
USER QUESTION
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
{question}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
YOUR RESPONSE (Python code only, no markdown, assign to `result`):
"""

    prompt = PromptTemplate(
        input_variables=["system_prompt", "schema", "question"],
        template=template,
    )

    # The modern way: chain prompt and llm with the pipe operator
    chain = prompt | llm

    last_error = None

    for attempt in range(1, max_retries + 1):
        try:
            response = chain.invoke({
                "system_prompt": system_prompt,
                "schema": schema,
                "question": question,
            })

            # Modern LangChain returns an AIMessage object — get text with .content
            raw_code = response.content.strip()

            if not raw_code:
                raise LLMError("Gemini returned an empty response. Please try again.")

            return _strip_markdown(raw_code)

        except LLMError:
            raise

        except Exception as e:
            last_error = e
            error_msg = str(e).lower()

            # Rate limit — exponential backoff
            if "quota" in error_msg or "rate" in error_msg or "429" in error_msg:
                wait_time = 2 ** attempt
                if attempt < max_retries:
                    time.sleep(wait_time)
                    continue

            if attempt < max_retries:
                time.sleep(1)
                continue

    raise LLMError(
        f"Failed to get a response from Gemini after {max_retries} attempts.\n"
        f"Last error: {last_error}"
    )