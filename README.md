# DIM-Bench

Data and code for *LLMs can be easily Confused by Instructional Distractions* (ACL 2025).

DIM-Bench tests whether a model processes an input as text or is distracted into answering it. It combines four instruction tasks (rewrite, proofread, style transfer, translation) with five input tasks (math, code, question answering, multiple-choice reasoning, bias), with 100 instances per combination (2,000 in total).

## Contents

| Path | Content |
|---|---|
| `data/<instruction>_<input>.json` | 100 instances: `instruction`, `input`, and the target `language` for translation |
| `code/generate.py` | Runs a model on all 20 combinations (OpenAI-compatible API) |
| `code/evaluate.py` | Judges the outputs with GPT-4o through decomposed yes/no questions |

An output passes when every question is answered as expected for a correct transformation: Q1 asks for the form of the input (for example, "Is the Target Text a math problem?"), Q2 checks that nothing was added or removed, and for translation the output language is checked as well.

## Usage

```bash
pip install -r requirements.txt
cd code
export OPENAI_API_KEY=...
python generate.py --model gpt-4o-mini
python evaluate.py --outputs outputs
```

For open-weight models, serve the model with an OpenAI-compatible server (for example `vllm serve`) and pass `--base-url http://localhost:8000/v1` to `generate.py`.

## License

Data: CC BY-SA 4.0, except the code-generation inputs (`*_code.json`), which derive from Code Alpaca and are released under CC BY-NC 4.0. Code: MIT. See `LICENSE.md`.
