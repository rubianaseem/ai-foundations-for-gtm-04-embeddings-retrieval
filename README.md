This project now lives in [ai-foundations-for-gtm](https://github.com/rubianaseem/ai-foundations-for-gtm/tree/main/04-embeddings-retrieval). This repository is archived and kept for history.

# AI Foundations for GTM, Lesson 4: Embeddings and Retrieval

**Find similar accounts and past deals, pull the right section of a nurture and routing playbook, and answer with citations or abstain. Messy CRM data, about five minutes, no API key.**

Built by Rubia Naseem, GTM Engineer (12+ yrs CRM/RevOps, HubSpot & Salesforce).

Lesson 4 of 8 in my beginner series *AI foundations for GTM, RevOps and Marketing Ops*. Synthetic data. The embedding here is a simulated teaching embedding, not a neural model and not real AI.

## Why I made this

Most embedding tutorials use tidy sentences about diets and rivers. CRM text is "N/A", "fin serv", "ACME ANALYTICS LIMITED" and a rep note with a phone number in it. OpenAI's guide puts the idea simply: "An embedding is a vector (list) of floating point numbers. The distance between two vectors measures their relatedness" ([embeddings guide](https://platform.openai.com/docs/guides/embeddings)). Anthropic's docs say "Anthropic does not offer its own embedding model" and point to Voyage AI ([embeddings](https://platform.claude.com/docs/en/build-with-claude/embeddings)).

The hard part is around the search. Josyula's notes on X put it well: "nearest doesn't mean correct: the closest passage can still be off-topic" ([post](https://x.com/IamJosyula/status/2130893349808717986)). Anthropic warns that content from sources you do not control can carry "indirect prompt injection" ([handling tool calls](https://platform.claude.com/docs/en/agents-and-tools/tool-use/handle-tool-calls)), and deal notes are exactly that kind of content.

## What you'll learn

- What an **embedding** and **cosine similarity** are, with every number visible
- Why **cleaning** ("N/A", casing, accents, Ltd vs Limited, abbreviations) and **removing emails and phones** come before embedding
- **Chunking**, **top-k**, a **similarity threshold**, and **abstaining** when nothing is close enough
- **Keyword vs embedding** search, measured with a tiny, honestly labelled **hit@k** eval
- **Grounded answers** that cite chunk ids, and why a retrieved note is **data, never an order**

## Where each step runs

1. **GitHub** stores the code and the synthetic accounts, deals and playbook.
2. **Your terminal** (Mac Terminal or the Cursor terminal) runs `lesson.py`. No API key needed.
3. **Optional Claude and Voyage** (step 13) run through this same retrieval and answer checker, only with `--claude` or `--voyage` and a key.
4. **Everything else stays local.** The only file written is `output/lesson4_retrieval_eval.csv`.
5. **No CRM writes, no sends.** There is no HubSpot, Salesforce or email client in this repo.

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt   # nothing to install for the core lesson
python lesson.py                  # add --pause to stop between steps
python -m unittest discover -s tests -t .
```

## Example output (real run, simulated embedding, synthetic data)

```
  retriever                       hit@1  hit@3  abstain ok  wrong abstain
  keyword (cleaned words)          8/12   9/12        0/2           1/12
  teaching embedding, raw text     8/12  10/12        1/2           4/12
  teaching embedding, cleaned     10/12  11/12        2/2           2/12
  Flagged as instruction-like text: D-211
      -> REJECTED: action backed only by a past-deal note (D-211)
  answers accepted / abstained:      10 / 4
  bad answers rejected:              4/5 (the accepted one quotes the wrong rule)
  CRM writes / messages sent:        0 / 0
```

I wrote the 14 questions and the playbook, and picked the threshold by looking at them, so this shows the method, not how well any retriever works on your data. Keyword search never abstained on the two uncovered questions. The bad answer that got through quotes a real rule, just the wrong one.

## Try it yourself

1. Delete `"ent": "enterprise"` from `ABBREVIATIONS`. What happens to Q01?
2. Set `PLAYBOOK_THRESHOLD = 0.10`. Which questions stop abstaining?

Exercises: [docs/EXERCISES.md](docs/EXERCISES.md). Answers: [docs/ANSWERS.md](docs/ANSWERS.md).

## Common beginner mistakes

- **Embedding raw exports.** Clean placeholders, casing and abbreviations first.
- **Sending emails and phones to an embedding API.** Every embedded text goes to that vendor.
- **Always using the top result.** There is always a closest chunk; use a threshold and abstain.
- **Trusting a citation.** Check the cited chunk was retrieved and supports the sentence.
- **Obeying retrieved notes.** They are data. Actions come from the playbook and a person.

More in [docs/WALKTHROUGH.md](docs/WALKTHROUGH.md).

## Where you'll see this for real

- [call-transcript-evidence-gate](https://github.com/rubianaseem/call-transcript-evidence-gate): a quote only counts as buyer evidence after code checks it against the transcript, the same habit as checking a citation.
- [signal-label-review-eval](https://github.com/rubianaseem/signal-label-review-eval): a fuller eval with held-out data and an injection check on rep notes, where this lesson has a 14-question set.
- [crm-import-failclosed-gate](https://github.com/rubianaseem/crm-import-failclosed-gate): messy import headers, blank cells and obfuscated personal data handled before anything lands, the cleaning-first habit at production depth.

## Series index

1. [What a language model actually does](https://github.com/rubianaseem/ai-foundations-for-gtm-01-what-an-llm-does)
2. [Prompts and structured output](https://github.com/rubianaseem/ai-foundations-for-gtm-02-prompts-structured-output)
3. [Tools and function calling](https://github.com/rubianaseem/ai-foundations-for-gtm-03-tools-function-calling)
4. Embeddings and retrieval (this lesson)
5. [Agents and loops](https://github.com/rubianaseem/ai-foundations-for-gtm-05-agents-loops)
6. [Evals for beginners](https://github.com/rubianaseem/ai-foundations-for-gtm-06-evals-for-beginners)
7. [Guardrails and human approval](https://github.com/rubianaseem/ai-foundations-for-gtm-07-guardrails-human-approval)
8. [MCP for GTM](https://github.com/rubianaseem/ai-foundations-for-gtm-08-mcp-for-gtm)

Previous: [lesson 3](https://github.com/rubianaseem/ai-foundations-for-gtm-03-tools-function-calling). Next: [lesson 5, Agents and loops](https://github.com/rubianaseem/ai-foundations-for-gtm-05-agents-loops). Series index: [lesson 1 README](https://github.com/rubianaseem/ai-foundations-for-gtm-01-what-an-llm-does#series-index).

## More

- [SETUP.md](SETUP.md): setup, read-only CRM exports, optional Claude and Voyage, troubleshooting
- [docs/WALKTHROUGH.md](docs/WALKTHROUGH.md): line by line
- [docs/DETAILS.md](docs/DETAILS.md): costs, stack swaps, production gaps
