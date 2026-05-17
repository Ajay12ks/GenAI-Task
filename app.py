"""
app.py
------
Main entry point. Run with: python app.py
Opens browser at http://localhost:7860
"""

import os
import sys
import gradio as gr
from dotenv import load_dotenv

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
load_dotenv()

from core.data_loader import load_csv, get_column_summary
from core.analyst import run_analysis
from core.visualizer import maybe_create_chart
from utils.formatter import format_result, format_code_block
from utils.error_handler import format_error_for_ui, validate_question, DataLoadError

EXAMPLE_QUESTIONS = [
    "Which product generated the highest revenue?",
    "Show monthly sales trends.",
    "Find rows with missing values.",
    "Which category has the maximum profit?",
    "What are the top 5 selling products?",
    "What is the average order value?",
    "Show the distribution of profit.",
    "Which region has the lowest sales?",
    "Show total revenue by category.",
]

# ── Handler functions ──────────────────────────────────────────────────────────

def handle_file_upload(file, df_state):
    if file is None:
        return df_state, "⬆️ Upload a CSV file to get started.", ""
    try:
        df = load_csv(file.name)
        summary = get_column_summary(df)
        status = (
            f"✅ **{os.path.basename(file.name)}** loaded!\n\n"
            f"{df.shape[0]:,} rows × {df.shape[1]} columns"
        )
        return df, status, summary
    except DataLoadError as e:
        return None, format_error_for_ui(e), ""
    except Exception as e:
        return None, f"❌ Unexpected error: {e}", ""


def handle_question(question: str, df_state):
    if df_state is None:
        return "⚠️ **No data loaded.** Please upload a CSV file first.", None, ""

    q_error = validate_question(question)
    if q_error:
        return f"⚠️ {q_error}", None, ""

    try:
        analysis    = run_analysis(df=df_state, question=question)
        result      = analysis["result"]
        code        = analysis["code"]
        result_type = analysis["result_type"]

        answer_md  = format_result(result, result_type, question)
        chart_path = maybe_create_chart(result, question, result_type)
        code_md    = format_code_block(code)

        return answer_md, chart_path, code_md

    except Exception as e:
        return format_error_for_ui(e), None, ""


def clear_all(df_state):
    return df_state, "", None, ""


# ── UI ─────────────────────────────────────────────────────────────────────────

custom_css = """
.gradio-container { font-family: 'Inter', sans-serif !important; max-width: 1400px !important; }
.ask-btn {
    background: linear-gradient(135deg, #4F8EF7, #6B73FF) !important;
    border: none !important; color: white !important;
    font-weight: 600 !important; border-radius: 8px !important;
}
.ask-btn:hover { transform: translateY(-1px) !important; box-shadow: 0 4px 20px rgba(79,142,247,0.4) !important; }
footer { display: none !important; }
"""

with gr.Blocks(
    theme=gr.themes.Base(primary_hue=gr.themes.colors.blue, neutral_hue=gr.themes.colors.slate),
    css=custom_css,
    title="GenAI Data Assistant",
) as app:

    df_state = gr.State(value=None)

    # ── Header ──
    gr.HTML("""
        <div style="background:linear-gradient(135deg,#1e3a5f,#0f1117);
                    border-radius:12px; padding:24px 32px; margin-bottom:16px;
                    border:1px solid #2D3748;">
            <h1 style="color:#4F8EF7; margin:0; font-size:2rem;">🤖 GenAI Data Assistant</h1>
            <p style="color:#A0AEC0; margin:6px 0 0 0;">
                Upload a CSV dataset · Ask questions in plain English · Powered by Gemini + LangChain
            </p>
        </div>
    """)

    with gr.Row():

        # ── LEFT PANEL ──────────────────────────────────────────────────────
        with gr.Column(scale=1, min_width=280):

            gr.Markdown("### 📂 Load Dataset")
            file_input = gr.File(
                label="Upload CSV File",
                file_types=[".csv", ".tsv"],
                type="filepath",
            )
            file_status = gr.Markdown("⬆️ Upload a CSV file to get started.")

            gr.Markdown("---")
            gr.Markdown("### 📊 Dataset Info")
            dataset_info = gr.Markdown("*No data loaded yet.*")

            gr.Markdown("---")
            gr.Markdown("### 💡 Example Questions")
            gr.Markdown("*Click any question to fill the input box:*")

            example_btns = []
            for q in EXAMPLE_QUESTIONS:
                btn = gr.Button(value=q, size="sm", variant="secondary")
                example_btns.append(btn)

        # ── RIGHT / MAIN ─────────────────────────────────────────────────────
        with gr.Column(scale=3):

            gr.Markdown("### 💬 Ask Your Question")

            with gr.Row():
                question_input = gr.Textbox(
                    label="",
                    placeholder='e.g. "Which product generated the highest revenue?"',
                    lines=2,
                    max_lines=4,
                    scale=5,
                    show_label=False,
                )
                ask_btn = gr.Button("Ask ✨", variant="primary", scale=1, elem_classes="ask-btn")

            gr.HTML("<hr style='border-color:#2D3748; margin:16px 0'>")

            gr.Markdown("### 📋 Answer")
            answer_output = gr.Markdown(value="*Your answer will appear here...*")

            chart_output = gr.Image(
                label="📈 Chart",
                type="filepath",
                show_label=True,
            )

            with gr.Accordion("🧬 Generated Code", open=False):
                gr.Markdown("*The Python/Pandas code Gemini generated:*")
                code_output = gr.Markdown(value="")

            clear_btn = gr.Button("🗑️ Clear Output", variant="secondary", size="sm")

    # ── Events ────────────────────────────────────────────────────────────────

    file_input.change(
        fn=handle_file_upload,
        inputs=[file_input, df_state],
        outputs=[df_state, file_status, dataset_info],
    )

    ask_btn.click(
        fn=handle_question,
        inputs=[question_input, df_state],
        outputs=[answer_output, chart_output, code_output],
    )

    question_input.submit(
        fn=handle_question,
        inputs=[question_input, df_state],
        outputs=[answer_output, chart_output, code_output],
    )

    clear_btn.click(
        fn=clear_all,
        inputs=[df_state],
        outputs=[df_state, answer_output, chart_output, code_output],
    )

    # Wire example question buttons
    for btn in example_btns:
        btn.click(fn=lambda q=btn.value: q, outputs=[question_input])


# ── Entry point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 50)
    print("  🤖  GenAI Data Assistant")
    print("=" * 50)

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or api_key == "your_gemini_api_key_here":
        print("\n⚠️  WARNING: GEMINI_API_KEY not set!")
        print("   1. Get a free key at https://aistudio.google.com/app/apikey")
        print("   2. Copy .env.example → .env")
        print("   3. Set GEMINI_API_KEY=your_key in .env\n")

    print("  Opening at http://localhost:7860\n")

    app.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True,
        inbrowser=True,
    )