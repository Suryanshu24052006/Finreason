"""FinReason demo (Hugging Face Space, CPU): ask a numeric question about a report page."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import gradio as gr
from huggingface_hub import hf_hub_download
from llama_cpp import Llama

from finreason.data import Example
from finreason.evaluate import user_budget
from finreason.program import ProgramError, trace
from finreason.prompts import build_context, build_messages, extract_program, table_to_markdown

REPO = os.environ.get("FINREASON_REPO", "Suryanshu24052006/finreason-1.5b-gguf")
FILE = os.environ.get("FINREASON_FILE", "finreason-q4_k_m.gguf")
EXAMPLES = json.loads((Path(__file__).parent / "examples.json").read_text(encoding="utf-8"))

llm = Llama(model_path=hf_hub_download(REPO, FILE), n_ctx=2048, n_threads=os.cpu_count(), verbose=False)


def count(text: str) -> int:
    return len(llm.tokenize(text.encode(), add_bos=False))


BUDGET = user_budget(count, [])


def parse_table(text: str) -> list[list[str]]:
    """Accept a pasted Markdown table or tab/comma-separated rows."""
    rows = []
    for line in text.strip().splitlines():
        line = line.strip()
        if not line or set(line) <= set("|-: "):
            continue
        if line.startswith("|"):
            rows.append([c.strip() for c in line.strip("|").split("|")])
        elif "\t" in line:
            rows.append([c.strip() for c in line.split("\t")])
        else:
            rows.append([c.strip() for c in line.split(",")])
    return rows


def load_example(index: int):
    ex = EXAMPLES[index]
    return ex["pre_text"], table_to_markdown(ex["table"]), ex["post_text"], ex["question"]


def answer(pre_text: str, table_text: str, post_text: str, question: str):
    if not question.strip():
        yield "", "Please type a question.", [], ""
        return
    table = parse_table(table_text)
    ex = Example(id="demo", pre_text=[pre_text], table=table, post_text=[post_text],
                 question=question.strip(), program="", answer=0.0, gold_inds={})
    ctx = build_context(ex, count, BUDGET)
    messages = build_messages(ex, count, [], BUDGET)
    began, text = time.perf_counter(), ""
    for chunk in llm.create_chat_completion(messages=messages, temperature=0.0, max_tokens=256, stream=True):
        text += chunk["choices"][0]["delta"].get("content", "")
        yield text, "", [], ""
    seconds = time.perf_counter() - began
    note = f"{seconds:.1f} s on a free CPU" + (" (long page: some text was trimmed)" if ctx.trimmed else "")
    program = extract_program(text)
    if program is None:
        yield text, "The model did not write a valid program.", [], note
        return
    try:
        steps = trace(program, table)
    except ProgramError as err:
        yield text, f"The program could not run: {err}", [], note
        return
    rows = [[f"#{i}", s.op, ", ".join(s.args), r] for i, (s, r) in enumerate(steps)]
    final = steps[-1][1]
    shown = final if isinstance(final, str) else f"{final:,.5g}"
    yield text, f"Answer: {shown}", rows, note


with gr.Blocks(title="FinReason") as demo:
    gr.Markdown(
        "# FinReason\nA 1.5B model, fine-tuned and RL-trained on FinQA, answers numeric questions "
        "about a financial report by writing a small calculation program. Python runs the program, "
        "so every step can be checked."
    )
    with gr.Row():
        picker = gr.Dropdown(
            choices=[(f"{i + 1}. {e['question']}", i) for i, e in enumerate(EXAMPLES)],
            label="Example page from the FinQA test set", value=None,
        )
    with gr.Row():
        with gr.Column():
            pre = gr.Textbox(label="Text before the table", lines=4)
            table = gr.Textbox(label="Table (Markdown, or comma/tab separated)", lines=6)
            post = gr.Textbox(label="Text after the table", lines=3)
            question = gr.Textbox(label="Question")
            go = gr.Button("Answer", variant="primary")
        with gr.Column():
            raw = gr.Textbox(label="Model output", lines=3)
            final = gr.Markdown()
            steps = gr.Dataframe(headers=["step", "op", "args", "result"], label="Calculation")
            timing = gr.Markdown()
    picker.change(load_example, picker, [pre, table, post, question])
    go.click(answer, [pre, table, post, question], [raw, final, steps, timing])

if __name__ == "__main__":
    demo.launch()
