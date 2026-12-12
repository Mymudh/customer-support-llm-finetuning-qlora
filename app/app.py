
import json
import os
from pathlib import Path

import gradio as gr
from dotenv import load_dotenv
from google import genai
from google.genai import types

ROOT = Path(__file__).resolve().parent.parent

load_dotenv(ROOT / ".env")

RESULTS_PATH = ROOT / "results" / "eval_results.json"

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "").strip()


def load_results():
    if not RESULTS_PATH.exists():
        return None

    try:
        return json.loads(
            RESULTS_PATH.read_text(encoding="utf-8")
        )
    except (json.JSONDecodeError, OSError):
        return None


def scores_markdown(results):
    if not results:
        return "Evaluation results are not available."

    base = results.get("base", {})
    ft = results.get("finetuned", {})

    rows = [
        "| Metric | Base | Fine-tuned |",
        "|---|---:|---:|"
    ]

    metrics = [
        ("Intent accuracy", "classification", "accuracy", ".1%"),
        ("Intent macro-F1", "classification", "macro_f1", ".3f"),
        ("Priority accuracy", "priority", "accuracy", ".1%")
    ]

    for label, section, metric, fmt in metrics:
        b = base.get(section, {}).get(metric)
        f = ft.get(section, {}).get(metric)

        if b is not None and f is not None:
            rows.append(
                f"| {label} | {format(b, fmt)} | **{format(f, fmt)}** |"
            )

    base_reply = base.get("reply_metrics", {})
    ft_reply = ft.get("reply_metrics", {})

    reply_metrics = [
        ("Reply ROUGE-L", "rouge_l", ".3f"),
        ("Placeholder fidelity", "placeholder_fidelity", ".1%")
    ]

    for label, metric, fmt in reply_metrics:
        b = base_reply.get(metric)
        f = ft_reply.get(metric)

        if b is not None and f is not None:
            rows.append(
                f"| {label} | {format(b, fmt)} | **{format(f, fmt)}** |"
            )

    n_test = results.get("n_test", "N/A")

    rows.append(
        f"\n*Evaluation on {n_test} held-out tickets. "
        "These are recorded model evaluation results, not Gemini results.*"
    )

    return "\n".join(rows)


def triage_with_gemini(ticket):
    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise ValueError("GEMINI_API_KEY is not configured.")

    if not GEMINI_MODEL:
        raise ValueError("GEMINI_MODEL is not configured.")

    client = genai.Client(api_key=api_key)

    system_prompt = """
You are an expert customer support ticket triage assistant.

Analyze the customer's support ticket and return a structured JSON response.

Determine:
1. Intent: A short machine-readable category.
2. Priority: Low, Medium, High, or Critical.
3. Priority reason: Explain why this priority was selected.
4. Department: The appropriate support department.
5. Draft reply: A professional and helpful customer response.

Rules:
- Do not invent customer information.
- Do not claim an issue has been resolved.
- Preserve placeholders when necessary.
- Keep replies professional and helpful.
- Return valid JSON only.
"""

    prompt = f"""
Analyze this customer support ticket:

{ticket}

Return JSON using exactly these keys:

{{
    "intent": "string",
    "priority": "Low, Medium, High, or Critical",
    "priority_reason": "string",
    "department": "string",
    "draft_reply": "string"
}}
"""

    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            response_mime_type="application/json",
            temperature=0.2
        )
    )

    if not response.text:
        raise ValueError("Gemini returned an empty response.")

    result = json.loads(response.text)

    required_fields = [
        "intent",
        "priority",
        "priority_reason",
        "department",
        "draft_reply"
    ]

    for field in required_fields:
        value = result.get(field)

        if not isinstance(value, str) or not value.strip():
            raise ValueError(
                f"Gemini returned an invalid {field} field."
            )

    allowed_priorities = [
        "Low",
        "Medium",
        "High",
        "Critical"
    ]

    priority = result["priority"].strip().capitalize()

    if priority not in allowed_priorities:
        raise ValueError("Gemini returned an unsupported priority.")

    result["priority"] = priority

    return result


def format_triage(result):
    return f"""
### Ticket Analysis

**Intent:** `{result["intent"]}`

**Priority:** `{result["priority"]}`

**Priority Reason:** {result["priority_reason"]}

**Department:** {result["department"]}

---

### Suggested Customer Reply

{result["draft_reply"]}
"""


def run(ticket):
    ticket = (ticket or "").strip()

    if not ticket:
        return "Please enter a support ticket."

    if len(ticket) > 10000:
        return "Ticket is too long. Please enter fewer than 10,000 characters."

    try:
        result = triage_with_gemini(ticket)
        return format_triage(result)

    except json.JSONDecodeError:
        return "### Inference Error\n\nGemini returned invalid JSON. Please try again."

    except Exception as error:
        return (
            f"### Inference Error\n\n"
            f"{type(error).__name__}: {error}"
        )


def build_app():
    results = load_results()

    with gr.Blocks(
        title="TicketTriage-LoRA",
        theme=gr.themes.Soft()
    ) as demo:

        gr.Markdown(
            """
# 🎫 TicketTriage-LoRA

AI-powered customer support ticket classification
and automated response generation.

QLoRA + DoRA fine-tuned Qwen3-8B evaluation results
with Gemini-powered live ticket inference.
"""
        )

        gr.Markdown(scores_markdown(results))

        gr.Markdown(
            f"**Live Inference Backend:** Gemini API (`{GEMINI_MODEL or 'Not configured'}`)"
        )

        gr.Markdown("### Submit a Support Ticket")

        ticket_box = gr.Textbox(
            label="Support Ticket",
            lines=5,
            placeholder="Example: I cannot log into my account."
        )

        btn = gr.Button(
            "Analyze Ticket",
            variant="primary"
        )

        output = gr.Markdown(
            label="Gemini Triage Results"
        )

        gr.Examples(
            examples=[
                "I cannot log into my account.",
                "I was charged twice for order 5531.",
                "My package has not arrived yet.",
                "I want to cancel my recent purchase.",
                "My account has been locked and I need urgent help."
            ],
            inputs=ticket_box
        )

        btn.click(
            fn=run,
            inputs=ticket_box,
            outputs=output
        )

        ticket_box.submit(
            fn=run,
            inputs=ticket_box,
            outputs=output
        )

    return demo


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))

    demo = build_app()

    demo.queue().launch(
        server_name="0.0.0.0",
        server_port=port,
        share=False
    )
