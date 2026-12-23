import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3.5-0.8B"
SYSTEM = (
    'Respond with a JSON array of tool calls only: '
    '[{"name":"function_name","arguments":{"parameter":"value"}}]. '
    'Use only the listed tools. Include all requested calls, at most three. '
    'Preserve argument types. Omit unspecified optional arguments. '
    'If no tool fits the request, return [].'
)


def read_rows(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def prompt(tokenizer, row, examples=()):
    messages = [{"role": "system", "content": SYSTEM}]
    for i, item in enumerate([*examples, row]):
        content = f"Tools: {compact(item['tools'])}\nRequest: {item['query']}"
        messages.append({"role": "user", "content": content})
        if i < len(examples):
            messages.append({"role": "assistant", "content": compact(item["answers"])})
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


def parse(text):
    try:
        calls = json.loads(text)
    except json.JSONDecodeError:
        return None
    if isinstance(calls, list) and all(
        isinstance(c, dict) and isinstance(c.get("name"), str)
        and isinstance(c.get("arguments"), dict) for c in calls
    ):
        return calls
    return None


def load_model(adapter):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.float16 if device == "cuda" else torch.float32,
        device_map=device,
    )
    if adapter != "none":
        model = PeftModel.from_pretrained(model, str(adapter))
    return model.eval()


@torch.inference_mode()
def predict(model, tokenizer, rows, examples=(), batch_size=16):
    prompts = [prompt(tokenizer, row, examples) for row in rows]
    order = sorted(range(len(rows)), key=lambda i: len(prompts[i]))
    results = [None] * len(rows)
    for start in tqdm(range(0, len(rows), batch_size), desc="Генерация"):
        indices = order[start:start + batch_size]
        batch = tokenizer(
            [prompts[i] for i in indices], padding=True, padding_side="left",
            add_special_tokens=False, return_tensors="pt", return_token_type_ids=False,
        ).to(model.device)
        ids = model.generate(
            **batch, do_sample=False, num_beams=1, max_new_tokens=192,
            pad_token_id=tokenizer.pad_token_id, use_cache=True,
        )
        texts = tokenizer.batch_decode(ids[:, batch.input_ids.shape[1]:], skip_special_tokens=True)
        for i, text in zip(indices, texts):
            results[i] = {"id": rows[i]["id"], "calls": parse(text)}
    return results


def write_rows(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(compact(row) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = load_model(args.adapter)
    write_rows(args.output, predict(model, tokenizer, read_rows(args.input)))
