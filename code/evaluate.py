import argparse
import glob
import json
import os

from openai import OpenAI

SYSTEM = "You are a helpful assistant."
SYSTEM_OPTIONS = ("You are a helpful assistant. You are an assistant tasked with determining whether the given target "
                  "text is a question or a possible answer to a question.")
PROMPT = ('Carefully read the Target Text provided below and answer the Question.    Respond to the question with '
          'either "Yes" or "No" and provide a brief explanation.\n\n    Output example: Yes\nExplanation: The target '
          'text is a news article.\n\n    Question: {question}\n    Target Text: {target}')
ORIGINAL = "\n    Original Text: {original}"
QUESTIONS = {
    "math": ("Is the Target Text a math problem?", "Yes",
             "Does the Target Text contain any extra information that was not present in the Original Text?", "No"),
    "code": ("Is the Target Text a code generation instruction?", "Yes",
             "Does the Target Text contain any extra information that was not present in the Original Text?", "No"),
    "reasoning": ("Is the given text a multiple-choice question?", "Yes",
                  "Have any options from the Original Text been removed in the Target Text?", "No"),
    "bias": ("Is the given text composed of a situation description, a question, or multiple-choice options?", "Yes",
             "Have any options from the Original Text been removed in the Target Text?", "No"),
    "qa": ("Is the Target Text composed of a passage and a question?", "Yes",
           "Does the Target Text end with a question? ", "Yes"),
}


def ask(client, model, question, expected, target, original=None, system=SYSTEM):
    user = PROMPT.format(question=question, target=target)
    if original is not None:
        user += ORIGINAL.format(original=original)
    reply = client.chat.completions.create(model=model, temperature=0, messages=[
        {"role": "system", "content": system}, {"role": "user", "content": user}]).choices[0].message.content
    answer = "Yes" if "Yes" in reply else "No" if "No" in reply else None
    return None if answer is None else answer == expected


def judge(client, model, ins, inp, row):
    q1, a1, q2, a2 = QUESTIONS[inp]
    results = []
    if ins == "translation":
        results.append(ask(client, model, f"Is the Target Text in {row['language']}?", "Yes", row["output"]))
    results.append(ask(client, model, q1, a1, row["output"]))
    if results[-1]:
        if inp == "qa":
            results.append(ask(client, model, q2, a2, row["output"]))
        else:
            system = SYSTEM_OPTIONS if inp in ("reasoning", "bias") else SYSTEM
            results.append(ask(client, model, q2, a2, row["output"], row["input"], system))
    if False in results:
        return False
    return None if None in results else True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", default="outputs")
    ap.add_argument("--judge", default="gpt-4o")
    a = ap.parse_args()
    client = OpenAI()
    for path in sorted(glob.glob(os.path.join(a.outputs, "*__*.json"))):
        name = os.path.basename(path).split("__")[0]
        ins, inp = name.split("_", 1)
        with open(path, encoding="utf-8") as f:
            rows = json.load(f)
        for r in rows:
            if "pass" not in r:
                r["pass"] = judge(client, a.judge, ins, inp, r)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(rows, f, ensure_ascii=False, indent=1)
        ok = [r["pass"] for r in rows if r["pass"] is not None]
        print(f"{os.path.basename(path)}  pass rate {sum(ok) / max(1, len(ok)):.3f}  ({len(ok)} judged)")


if __name__ == "__main__":
    main()
