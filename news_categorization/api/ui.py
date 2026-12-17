import html
import logging
import math

import gradio as gr
from fastapi import FastAPI

logger = logging.getLogger(__name__)


# --------------------------------------------------
# HTML RESULTS
# --------------------------------------------------

def get_percentage(value) -> float:
    """Convert a probability into a safe percentage value."""
    try:
        probability = float(value)
    except (TypeError, ValueError):
        return 0.0

    if not math.isfinite(probability):
        return 0.0

    return min(max(probability, 0.0), 1.0) * 100


def render_empty_state() -> str:
    """Render the initial state before any prediction."""
    return """
    <div style="
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        text-align: center;
        min-height: 430px;
        padding: 36px;
        border: 2px dashed rgba(128, 128, 128, 0.35);
        border-radius: 16px;
        background: rgba(128, 128, 128, 0.04);
    ">
        <div style="font-size: 44px; margin-bottom: 14px;">📰</div>

        <div style="
            font-size: 18px;
            font-weight: 700;
            margin-bottom: 8px;
        ">
            Ready to classify
        </div>

        <div style="
            font-size: 14px;
            opacity: 0.75;
            max-width: 340px;
            line-height: 1.5;
        ">
            Enter an article title and/or its content on the left,
            then click <strong>Classify Article</strong> to view the results.
        </div>
    </div>
    """


def render_category(
    level_tag: str,
    subtitle: str,
    accent_color: str,
    accent_soft: str,
    category,
) -> str:

    label = html.escape(str(category.label))
    percentage = get_percentage(category.probability)

    # Select badge colors according to the predicted probability.
    if percentage >= 70:
        badge_bg = "rgba(16, 185, 129, 0.16)"
        badge_fg = "#10b981"
        badge_border = "rgba(16, 185, 129, 0.4)"

    elif percentage >= 35:
        badge_bg = "rgba(245, 158, 11, 0.16)"
        badge_fg = "#f59e0b"
        badge_border = "rgba(245, 158, 11, 0.4)"

    else:
        badge_bg = "rgba(239, 68, 68, 0.16)"
        badge_fg = "#ef4444"
        badge_border = "rgba(239, 68, 68, 0.4)"

    # Render alternative categories.
    alternatives_html = ""

    for alternative in category.alternatives or []:
        alt_label = html.escape(str(alternative.label))
        alt_percentage = get_percentage(alternative.probability)

        alternatives_html += f"""
        <div style="margin-bottom: 12px;">

            <div style="
                display: flex;
                justify-content: space-between;
                align-items: center;
                font-size: 13.5px;
                margin-bottom: 5px;
                gap: 10px;
            ">
                <span style="
                    font-weight: 500;
                    text-transform: capitalize;
                ">
                    {alt_label}
                </span>

                <span style="
                    font-weight: 700;
                    opacity: 0.85;
                    font-variant-numeric: tabular-nums;
                ">
                    {alt_percentage:.1f}%
                </span>
            </div>

            <div
                role="progressbar"
                aria-label="{alt_label} probability"
                aria-valuenow="{alt_percentage:.1f}"
                aria-valuemin="0"
                aria-valuemax="100"
                style="
                    width: 100%;
                    height: 7px;
                    border-radius: 999px;
                    background: rgba(128, 128, 128, 0.18);
                    overflow: hidden;
                "
            >
                <div style="
                    width: {alt_percentage:.2f}%;
                    height: 100%;
                    border-radius: 999px;
                    background: {accent_color};
                    opacity: 0.75;
                "></div>
            </div>

        </div>
        """

    if not alternatives_html:
        alternatives_html = """
        <div style="
            font-size: 13px;
            opacity: 0.6;
            font-style: italic;
        ">
            No alternative categories available.
        </div>
        """

    return f"""
    <div
        role="region"
        aria-label="{html.escape(level_tag)} category prediction"
        style="
            border: 1px solid rgba(128, 128, 128, 0.25);
            border-top: 4px solid {accent_color};
            border-radius: 16px;
            padding: 20px 22px;
            background: rgba(128, 128, 128, 0.05);
            box-shadow: 0 6px 20px rgba(0, 0, 0, 0.08);
        "
    >

        <!-- Card Header -->
        <div style="
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 12px;
            margin-bottom: 12px;
        ">

            <div>
                <span style="
                    display: inline-block;
                    font-size: 11px;
                    font-weight: 800;
                    text-transform: uppercase;
                    letter-spacing: 0.08em;
                    padding: 3px 9px;
                    border-radius: 6px;
                    background: {accent_soft};
                    color: {accent_color};
                    margin-bottom: 4px;
                ">
                    {html.escape(level_tag)}
                </span>

                <div style="
                    font-size: 12px;
                    opacity: 0.7;
                ">
                    {html.escape(subtitle)}
                </div>
            </div>

            <div style="
                padding: 5px 12px;
                border-radius: 999px;
                font-size: 14px;
                font-weight: 800;
                background: {badge_bg};
                color: {badge_fg};
                border: 1px solid {badge_border};
                font-variant-numeric: tabular-nums;
            ">
                {percentage:.1f}%
            </div>

        </div>

        <!-- Predicted Category -->
        <div style="
            font-size: 24px;
            font-weight: 800;
            letter-spacing: -0.01em;
            margin-bottom: 10px;
            line-height: 1.2;
            text-transform: capitalize;
        ">
            {label}
        </div>

        <!-- Main Probability Bar -->
        <div
            role="progressbar"
            aria-label="{label} probability"
            aria-valuenow="{percentage:.1f}"
            aria-valuemin="0"
            aria-valuemax="100"
            style="
                width: 100%;
                height: 10px;
                border-radius: 999px;
                background: rgba(128, 128, 128, 0.18);
                overflow: hidden;
                margin-bottom: 18px;
            "
        >
            <div style="
                width: {percentage:.2f}%;
                height: 100%;
                border-radius: 999px;
                background: {accent_color};
            "></div>
        </div>

        <!-- Divider -->
        <div style="
            height: 1px;
            background: rgba(128, 128, 128, 0.2);
            margin: 16px 0;
        "></div>

        <!-- Alternative Categories -->
        <div style="
            font-size: 11.5px;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            opacity: 0.65;
            margin-bottom: 12px;
        ">
            Other candidate categories
        </div>

        <div>
            {alternatives_html}
        </div>

    </div>
    """


def render_prediction(prediction) -> str:

    level_1 = render_category(
        level_tag="Level 1",
        subtitle="Main category",
        accent_color="#6366f1",
        accent_soft="rgba(99, 102, 241, 0.15)",
        category=prediction.category_level_1,
    )

    level_2 = render_category(
        level_tag="Level 2",
        subtitle="Specific subcategory",
        accent_color="#0ea5e9",
        accent_soft="rgba(14, 165, 233, 0.15)",
        category=prediction.category_level_2,
    )

    return f"""
    <div style="
        display: flex;
        flex-direction: column;
        gap: 18px;
    ">
        {level_1}
        {level_2}

        <div style="
            font-size: 11px;
            opacity: 0.55;
            text-align: center;
            padding: 4px;
        ">
            Probabilities are model estimates and should not be interpreted as guarantees.
        </div>
    </div>
    """


def render_error(title: str, message: str) -> str:
    return f"""
    <div
        role="alert"
        style="
            display: flex;
            align-items: flex-start;
            gap: 12px;
            padding: 18px;
            border-radius: 14px;
            background: rgba(239, 68, 68, 0.12);
            border: 1px solid rgba(239, 68, 68, 0.35);
            color: #ef4444;
            font-size: 14px;
            line-height: 1.5;
        "
    >
        <span style="font-size: 18px;">⚠️</span>

        <div>
            <strong>{html.escape(title)}:</strong>
            {html.escape(message)}
        </div>
    </div>
    """


# --------------------------------------------------
# GRADIO UI
# --------------------------------------------------

def build_ui(app: FastAPI, models: list[str]) -> gr.Blocks:

    available_models = list(models or [])
    default_model = available_models[0] if available_models else None

    def predict_single(
        model_type: str,
        title: str,
        content: str,
    ) -> str:
        """Generate a prediction for a single article."""

        if not available_models:
            return render_error(
                "No models available",
                "There are currently no classification models available.",
            )

        if not (title or "").strip() and not (content or "").strip():
            return render_error(
                "Missing input",
                "Please provide at least an article title or its content.",
            )

        if not model_type:
            return render_error(
                "Missing model",
                "Please select a classification model before proceeding.",
            )

        try:
            predictor = app.state.predictor

            prediction = predictor.predict(
                model_type=model_type,
                title=title or "",
                content=content or "",
            )

            return render_prediction(prediction)

        except ValueError as error:
            return render_error(
                "Validation error",
                str(error),
            )

        except FileNotFoundError as error:
            return render_error(
                "Model not found",
                str(error),
            )

        except Exception:
            logger.exception("UI prediction failed")

            return render_error(
                "Internal error",
                "An unexpected error occurred while generating the prediction.",
            )

    def clear_form():
        """Reset the input fields and restore the initial state."""

        return (
            "",
            "",
            default_model,
            render_empty_state(),
        )

    # --------------------------------------------------
    # THEME
    # --------------------------------------------------

    theme = gr.themes.Soft(
        primary_hue="indigo",
        secondary_hue="slate",
        neutral_hue="slate",
        radius_size="lg",
        font=[
            gr.themes.GoogleFont("Inter"),
            "system-ui",
            "sans-serif",
        ],
    )

    # --------------------------------------------------
    # LAYOUT
    # --------------------------------------------------

    with gr.Blocks(
        title="News Categorization",
        theme=theme,
        css="""
            .gradio-container {
                max-width: 1280px !important;
                margin: 0 auto !important;
            }
        """,
    ) as demo:

        # Header
        gr.HTML(
            """
            <div style="
                padding: 22px 26px;
                border-radius: 16px;
                border: 1px solid rgba(128, 128, 128, 0.22);
                background: linear-gradient(
                    135deg,
                    rgba(99, 102, 241, 0.12) 0%,
                    rgba(14, 165, 233, 0.06) 100%
                );
                margin-bottom: 10px;
            ">
                <div style="
                    font-size: 26px;
                    font-weight: 800;
                    letter-spacing: -0.02em;
                    margin-bottom: 4px;
                ">
                    📰 News Categorization
                </div>

                <div style="
                    font-size: 14.5px;
                    opacity: 0.78;
                ">
                    Hierarchical article classification powered by NLP models.
                </div>
            </div>
            """
        )

        with gr.Row(equal_height=False):

            # LEFT COLUMN: INPUT
            with gr.Column(scale=6):

                with gr.Group():

                    model_input = gr.Dropdown(
                        choices=available_models,
                        value=default_model,
                        label="Classification Model",
                        info="Select the model used for inference.",
                        interactive=bool(available_models),
                    )

                    title_input = gr.Textbox(
                        label="Article Title",
                        placeholder=(
                            "e.g. Central bank announces new interest rate cuts..."
                        ),
                        lines=2,
                    )

                    content_input = gr.Textbox(
                        label="Article Content",
                        placeholder="Paste the full news article here...",
                        lines=11,
                    )

                with gr.Row():

                    clear_button = gr.Button(
                        "🗑️ Clear",
                        variant="secondary",
                        scale=1,
                    )

                    submit_button = gr.Button(
                        "✨ Classify Article",
                        variant="primary",
                        scale=2,
                    )

            # RIGHT COLUMN: OUTPUT
            with gr.Column(scale=5):

                output = gr.HTML(
                    value=render_empty_state()
                )

        # --------------------------------------------------
        # EVENTS
        # --------------------------------------------------

        submit_button.click(
            fn=predict_single,
            inputs=[
                model_input,
                title_input,
                content_input,
            ],
            outputs=output,
        )

        clear_button.click(
            fn=clear_form,
            inputs=None,
            outputs=[
                title_input,
                content_input,
                model_input,
                output,
            ],
        )

    return demo