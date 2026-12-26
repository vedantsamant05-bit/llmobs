# llmobs

Local LLM observability and regression testing. Python 3.10+ standard library and SQLite. No installs, no paid services.

```powershell
python llmobs.py run example.app:answer --cases example/cases.jsonl --prompt example/v1.txt
python llmobs.py run example.app:answer --cases example/cases.jsonl --prompt example/v2.txt   # regresses, exit 1
python llmobs.py serve
```

Then open http://127.0.0.1:8321.

## Use it on your app

Call `llmobs.llm(messages, model, retrieval=docs)` (or `llmobs.log_call(...)` if you already have a client), and expose
`answer(question, model, prompt, prompt_version) -> str`.

Cases are one JSON object per line. `expect` / `forbid` are case-insensitive substrings; `docs` are ids that must be retrieved.

A regression is a case that passed in the last run without regressions and fails now. Accept an intentional change with
`--baseline <run id>` pointing at the new run.

## Models

`--model mock` is offline and only echoes the prompt. It tests the plumbing, not answer quality.

- Ollama (free, local): `--model llama3.2`
- Free hosted tiers: set `LLMOBS_BASE_URL` and `LLMOBS_API_KEY` for Groq, Gemini's OpenAI-compatible endpoint, etc.

Costs come from `prices.json` (`model: [input, output]` USD per 1M tokens). Unlisted models show as unknown, not free.
The `mock` price is made up, for the demo.

Logs in `llmobs.db` contain full prompts and outputs. Keep it out of version control.

## RCIA

```powershell
git clone https://github.com/vedantsamant05-bit/RCIA RCIA   # or set RCIA_PATH to your copy
python llmobs.py run rcia_eval.adapter:answer --cases rcia_eval/cases.jsonl --prompt rcia_eval/prompt_v1.txt --model heuristic
```

`heuristic` is RCIA's built-in rules. With a real `--model`, its LLM calls go to your free provider instead of Anthropic,
and `--prompt` replaces the classification prompt. Exit code is 1 on this first run because some labelled pairs fail.
After changing `EVAL_LABELS`, regenerate the cases with `python rcia_eval/adapter.py`.

With LM Studio (free, local), check the port with `lms server status`:

```powershell
lms load google/gemma-4-e2b
$env:LLMOBS_BASE_URL="http://127.0.0.1:1235/v1"
python llmobs.py run rcia_eval.adapter:answer --cases rcia_eval/cases.jsonl --prompt rcia_eval/prompt_v1.txt --model google/gemma-4-e2b
```
