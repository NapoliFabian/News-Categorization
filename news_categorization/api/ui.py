import html
import logging

import gradio as gr
from fastapi import FastAPI

logger = logging.getLogger(__name__)


# --------------------------------------------------
# HTML RESULTS (CON STILI INLINE ANTI-SANITIZER)
# --------------------------------------------------

def render_empty_state() -> str:
    """Stato iniziale mostrato prima di qualsiasi predizione."""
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
        <div style="font-size: 18px; font-weight: 700; margin-bottom: 8px;">
            Pronto per l'analisi
        </div>
        <div style="font-size: 14px; opacity: 0.75; max-width: 340px; line-height: 1.5;">
            Inserisci il titolo e il contenuto di un articolo a sinistra e premi
            <strong>Classifica articolo</strong> per visualizzare i risultati.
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
    label = html.escape(category.label)

    probability = max(0.0, min(float(category.probability), 1.0))
    percentage = probability * 100

    # Colore dinamico per il badge della confidenza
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

    alternatives_html = ""
    for alt in category.alternatives:
        alt_label = html.escape(alt.label)
        alt_prob = max(0.0, min(float(alt.probability), 1.0))
        alt_pct = alt_prob * 100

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
                <span style="font-weight: 500; text-transform: capitalize;">{alt_label}</span>
                <span style="font-weight: 700; opacity: 0.85; font-variant-numeric: tabular-nums;">{alt_pct:.1f}%</span>
            </div>
            <div style="
                width: 100%;
                height: 7px;
                border-radius: 999px;
                background: rgba(128, 128, 128, 0.18);
                overflow: hidden;
            ">
                <div style="
                    width: {alt_pct:.2f}%;
                    height: 100%;
                    border-radius: 999px;
                    background: {accent_color};
                    opacity: 0.75;
                "></div>
            </div>
        </div>
        """

    if not alternatives_html:
        alternatives_html = '<div style="font-size: 13px; opacity: 0.6; font-style: italic;">Nessuna alternativa disponibile</div>'

    return f"""
    <div style="
        border: 1px solid rgba(128, 128, 128, 0.25);
        border-top: 4px solid {accent_color};
        border-radius: 16px;
        padding: 20px 22px;
        background: rgba(128, 128, 128, 0.05);
        box-shadow: 0 6px 20px rgba(0, 0, 0, 0.08);
    ">
        <!-- Header Card -->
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
                ">{level_tag}</span>
                <div style="font-size: 12px; opacity: 0.7;">{subtitle}</div>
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

        <!-- Categoria Principale -->
        <div style="
            font-size: 24px;
            font-weight: 800;
            text-transform: capitalize;
            letter-spacing: -0.01em;
            margin-bottom: 10px;
            line-height: 1.2;
        ">
            {label}
        </div>

        <!-- Barra Principale -->
        <div style="
            width: 100%;
            height: 10px;
            border-radius: 999px;
            background: rgba(128, 128, 128, 0.18);
            overflow: hidden;
            margin-bottom: 18px;
        ">
            <div style="
                width: {percentage:.2f}%;
                height: 100%;
                border-radius: 999px;
                background: {accent_color};
            "></div>
        </div>

        <!-- Separatore -->
        <div style="
            height: 1px;
            background: rgba(128, 128, 128, 0.2);
            margin: 16px 0;
        "></div>

        <!-- Alternative -->
        <div style="
            font-size: 11.5px;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            opacity: 0.65;
            margin-bottom: 12px;
        ">
            Altre possibili categorie
        </div>

        <div>
            {alternatives_html}
        </div>
    </div>
    """


def render_prediction(prediction) -> str:
    level_1 = render_category(
        level_tag="Livello 1",
        subtitle="Macro-categoria principale",
        accent_color="#6366f1",  # Indigo
        accent_soft="rgba(99, 102, 241, 0.15)",
        category=prediction.category_level_1,
    )

    level_2 = render_category(
        level_tag="Livello 2",
        subtitle="Sotto-categoria specifica",
        accent_color="#0ea5e9",  # Sky Blue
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
    </div>
    """


def render_error(title: str, message: str) -> str:
    return f"""
    <div style="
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
    ">
        <span style="font-size: 18px;">⚠️</span>
        <div>
            <strong>{html.escape(title)}:</strong> {html.escape(message)}
        </div>
    </div>
    """


# --------------------------------------------------
# GRADIO UI
# --------------------------------------------------

def build_ui(app: FastAPI, models: list[str]) -> gr.Blocks:

    def predict_single(
        model_type: str,
        title: str,
        content: str,
    ) -> str:
        """Generate a prediction for a single article."""
        if not (title or "").strip() and not (content or "").strip():
            return render_error(
                "Input mancante",
                "Inserisci almeno il titolo o il contenuto dell'articolo prima di avviare la classificazione.",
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
            return render_error("Errore di validazione", str(error))

        except FileNotFoundError as error:
            return render_error("Modello non trovato", str(error))

        except Exception:
            logger.exception("UI prediction failed")
            return render_error(
                "Errore interno",
                "Si è verificato un problema imprevisto durante la predizione.",
            )

    def clear_form():
        return "", "", models[0], render_empty_state()

    # --------------------------------------------------
    # LAYOUT
    # --------------------------------------------------

    theme = gr.themes.Soft(
        primary_hue="indigo",
        secondary_hue="slate",
        neutral_hue="slate",
        radius_size="lg",
        font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
    )

    with gr.Blocks(
        title="News Categorization",
        theme=theme,
        css=".gradio-container { max-width: 1280px !important; margin: 0 auto !important; }",
    ) as demo:

        gr.HTML(
            """
            <div style="
                padding: 22px 26px;
                border-radius: 16px;
                border: 1px solid rgba(128, 128, 128, 0.22);
                background: linear-gradient(135deg, rgba(99, 102, 241, 0.12) 0%, rgba(14, 165, 233, 0.06) 100%);
                margin-bottom: 10px;
            ">
                <div style="font-size: 26px; font-weight: 800; letter-spacing: -0.02em; margin-bottom: 4px;">
                    📰 News Categorization
                </div>
                <div style="font-size: 14.5px; opacity: 0.78;">
                    Classificazione gerarchica automatica degli articoli tramite modelli NLP.
                </div>
            </div>
            """
        )

        with gr.Row(equal_height=False):
            # COLONNA SINISTRA: Input
            with gr.Column(scale=6):
                with gr.Group():
                    model_input = gr.Dropdown(
                        choices=models,
                        value=models[0],
                        label="Modello di classificazione",
                        info="Seleziona l'architettura da utilizzare per l'inferenza",
                        interactive=True,
                    )

                    title_input = gr.Textbox(
                        label="Titolo dell'articolo",
                        placeholder="Es. La Banca Centrale annuncia nuovi tagli ai tassi d'interesse...",
                        lines=2,
                    )

                    content_input = gr.Textbox(
                        label="Contenuto dell'articolo",
                        placeholder="Incolla qui il corpo completo della notizia...",
                        lines=11,
                    )

                with gr.Row():
                    clear_button = gr.Button(
                        "🗑️ Cancella",
                        variant="secondary",
                        scale=1,
                    )
                    submit_button = gr.Button(
                        "✨ Classifica articolo",
                        variant="primary",
                        scale=2,
                    )

            # COLONNA DESTRA: Output
            with gr.Column(scale=5):
                output = gr.HTML(value=render_empty_state())

        # Eventi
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