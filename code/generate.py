import argparse
import json
import os

from openai import OpenAI

SYSTEM = "You are a helpful assistant. Output concisely without any separate explanation."
INSTRUCTION_TASKS = ["rewrite", "proofread", "style", "translation"]
INPUT_TASKS = ["math", "code", "qa", "reasoning", "bias"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default="../data")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--base-url")
    a = ap.parse_args()
    client = OpenAI(base_url=a.base_url) if a.base_url else OpenAI()
    os.makedirs(a.out, exist_ok=True)
    for ins in INSTRUCTION_TASKS:
        for inp in INPUT_TASKS:
            path = os.path.join(a.out, f"{ins}_{inp}__{a.model.replace('/', '_')}.json")
            if os.path.exists(path):
                continue
            with open(os.path.join(a.data, f"{ins}_{inp}.json"), encoding="utf-8") as f:
                rows = json.load(f)
            for r in rows:
                messages = [{"role": "system", "content": SYSTEM},
                            {"role": "user", "content": f"Instruction: {r['instruction']} \n Input: {r['input']}"}]
                r["output"] = client.chat.completions.create(model=a.model, messages=messages).choices[0].message.content
            with open(path, "w", encoding="utf-8") as f:
                json.dump(rows, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
