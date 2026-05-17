"""
visualizer.py
-------------
Auto-generates charts from analysis results.
Returns a file path Gradio can display, or None if no chart is appropriate.
"""

import tempfile
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend — required for Gradio
import matplotlib.pyplot as plt

COLORS = {
    "primary":    "#4F8EF7",
    "accent":     "#4FD1A5",
    "background": "#0F1117",
    "surface":    "#1A1D27",
    "text":       "#E2E8F0",
    "grid":       "#2D3748",
}

BAR_PALETTE = [
    "#4F8EF7", "#F76B4F", "#4FD1A5", "#F6C768",
    "#B794F4", "#FC8181", "#68D391", "#63B3ED",
]


def maybe_create_chart(result, question: str, result_type: str):
    """
    Decide whether to make a chart. Returns file path or None.
    """
    if result_type in ("scalar", "text", "error"):
        return None

    question_lower = question.lower()

    force_line = any(w in question_lower for w in [
        "trend", "over time", "monthly", "weekly", "daily",
        "growth", "timeline", "by month", "by year", "by week"
    ])
    force_hist = any(w in question_lower for w in [
        "distribution", "histogram", "spread", "frequency"
    ])

    try:
        if result_type == "series":
            return _chart_series(result, force_line=force_line, force_hist=force_hist)
        elif result_type == "dataframe":
            return _chart_dataframe(result, force_line=force_line, force_hist=force_hist)
    except Exception as e:
        print(f"[Visualizer] Chart creation failed (non-fatal): {e}")
        return None


def _chart_series(series: pd.Series, force_line=False, force_hist=False):
    if len(series) == 0:
        return None

    has_datetime_index = pd.api.types.is_datetime64_any_dtype(series.index)
    is_numeric = pd.api.types.is_numeric_dtype(series)

    if not is_numeric:
        return None

    fig, ax = _make_fig()

    if force_hist:
        ax.hist(series.dropna(), bins=20,
                color=COLORS["primary"], edgecolor=COLORS["surface"])
        ax.set_xlabel(series.name or "Value", color=COLORS["text"])
        ax.set_ylabel("Frequency", color=COLORS["text"])
        ax.set_title("Distribution", color=COLORS["text"], fontsize=14, fontweight="bold")

    elif has_datetime_index or force_line:
        ax.plot(series.index, series.values,
                color=COLORS["primary"], linewidth=2.5,
                marker="o", markersize=5, markerfacecolor=COLORS["accent"])
        ax.fill_between(series.index, series.values, alpha=0.15, color=COLORS["primary"])
        ax.set_xlabel("Date", color=COLORS["text"])
        ax.set_ylabel(series.name or "Value", color=COLORS["text"])
        ax.set_title(series.name or "Trend Over Time",
                     color=COLORS["text"], fontsize=14, fontweight="bold")
        plt.xticks(rotation=45, ha="right")

    else:
        plot_series = series.sort_values(ascending=False).head(20)
        colors = (BAR_PALETTE * 5)[:len(plot_series)]
        bars = ax.bar(range(len(plot_series)), plot_series.values, color=colors)
        ax.set_xticks(range(len(plot_series)))
        ax.set_xticklabels(
            [str(lbl)[:20] for lbl in plot_series.index],
            rotation=45, ha="right", color=COLORS["text"]
        )
        ax.set_ylabel(series.name or "Value", color=COLORS["text"])
        ax.set_title(series.name or "Results",
                     color=COLORS["text"], fontsize=14, fontweight="bold")
        _add_value_labels(ax, bars)

    _style_axes(ax)
    return _save_fig(fig)


def _chart_dataframe(df: pd.DataFrame, force_line=False, force_hist=False):
    if df.empty or len(df.columns) < 2:
        return None

    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
    label_cols = df.select_dtypes(exclude=np.number).columns.tolist()
    date_cols = df.select_dtypes(include=["datetime64"]).columns.tolist()

    if not numeric_cols:
        return None

    fig, ax = _make_fig()

    if (date_cols or force_line) and numeric_cols:
        x_col = date_cols[0] if date_cols else df.columns[0]
        y_col = numeric_cols[0]
        sorted_df = df.sort_values(x_col)
        ax.plot(sorted_df[x_col], sorted_df[y_col],
                color=COLORS["primary"], linewidth=2.5,
                marker="o", markersize=5, markerfacecolor=COLORS["accent"])
        ax.fill_between(sorted_df[x_col], sorted_df[y_col],
                        alpha=0.15, color=COLORS["primary"])
        ax.set_xlabel(x_col, color=COLORS["text"])
        ax.set_ylabel(y_col, color=COLORS["text"])
        ax.set_title(f"{y_col} over {x_col}",
                     color=COLORS["text"], fontsize=14, fontweight="bold")
        plt.xticks(rotation=45, ha="right")

    elif label_cols and numeric_cols:
        x_col = label_cols[0]
        y_col = numeric_cols[0]
        plot_df = df[[x_col, y_col]].sort_values(y_col, ascending=False).head(20)
        colors = (BAR_PALETTE * 5)[:len(plot_df)]
        bars = ax.bar(range(len(plot_df)), plot_df[y_col], color=colors)
        ax.set_xticks(range(len(plot_df)))
        ax.set_xticklabels(
            [str(v)[:20] for v in plot_df[x_col]],
            rotation=45, ha="right", color=COLORS["text"]
        )
        ax.set_ylabel(y_col, color=COLORS["text"])
        ax.set_title(f"{y_col} by {x_col}",
                     color=COLORS["text"], fontsize=14, fontweight="bold")
        _add_value_labels(ax, bars)

    elif len(numeric_cols) >= 2:
        x_col, y_col = numeric_cols[0], numeric_cols[1]
        ax.scatter(df[x_col], df[y_col],
                   color=COLORS["primary"], alpha=0.6,
                   edgecolors=COLORS["accent"], linewidth=0.5)
        ax.set_xlabel(x_col, color=COLORS["text"])
        ax.set_ylabel(y_col, color=COLORS["text"])
        ax.set_title(f"{x_col} vs {y_col}",
                     color=COLORS["text"], fontsize=14, fontweight="bold")
    else:
        plt.close(fig)
        return None

    _style_axes(ax)
    return _save_fig(fig)


def _make_fig():
    fig, ax = plt.subplots(figsize=(10, 5))
    fig.patch.set_facecolor(COLORS["background"])
    ax.set_facecolor(COLORS["surface"])
    return fig, ax


def _style_axes(ax):
    ax.tick_params(colors=COLORS["text"], labelsize=9)
    ax.spines["bottom"].set_color(COLORS["grid"])
    ax.spines["left"].set_color(COLORS["grid"])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.yaxis.grid(True, color=COLORS["grid"], linestyle="--", alpha=0.5)
    ax.set_axisbelow(True)
    plt.tight_layout()


def _add_value_labels(ax, bars):
    if len(bars) > 12:
        return
    for bar in bars:
        height = bar.get_height()
        if height == 0:
            continue
        ax.annotate(
            f"{height:,.0f}",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 4), textcoords="offset points",
            ha="center", va="bottom",
            color=COLORS["text"], fontsize=8,
        )


def _save_fig(fig) -> str:
    tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False, prefix="chart_")
    fig.savefig(tmp.name, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
    return tmp.name