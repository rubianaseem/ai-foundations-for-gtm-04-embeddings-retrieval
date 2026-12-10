# Details

## API cost assumptions

The default run makes no API calls and costs nothing. Only `--claude` (Anthropic) and `--voyage` (Voyage AI) call a paid API.

I have no access to anyone's billing account, so these are assumptions, not measurements:

- **Measured from this repo:** the system prompt is 577 characters. With `--claude`, 10 of the 14 test questions have chunks above the threshold and reach the model (the other 4 abstain before any call). Those 10 prompts average 1,197 characters (largest 1,487). At an assumed 4 characters per token that is about 300 input tokens per call. `max_tokens=300` caps the reply; a cited one-sentence answer is more like 60 tokens.
- **Claude price:** Anthropic's pricing page ([platform.claude.com/docs/en/about-claude/pricing](https://platform.claude.com/docs/en/about-claude/pricing), checked 10 Dec 2026) lists Claude Haiku 4.5 at $1 per million input tokens and $5 per million output tokens.
- **One Claude call:** about 300 x $1/1,000,000 + 60 x $5/1,000,000 = about $0.0006. Ten calls: under 1 US cent. Worst case, every reply hits the 300-token cap: about $0.0019 per call, under 3 cents for 14 calls.
- **Voyage:** the playbook chunks are 4,104 characters and the 14 questions 597 characters, about 1,200 tokens at the same 4-characters assumption (Voyage's own tokenizer will differ). Voyage's pricing page ([docs.voyageai.com/docs/pricing](https://docs.voyageai.com/docs/pricing), checked 10 Dec 2026) says the first 200 million tokens for voyage-4-lite are free for every account, then $0.02 per million tokens. This lesson's run is a rounding error inside the free allowance.
- Prices, free allowances and tokenizers change. Check the pages before relying on this.

Embedding is cheap per token, but you re-embed every time a record changes. Volume and refresh frequency, not the single call, decide the real bill.

## Stack-swap table

| This lesson uses | Swap for | What changes |
|---|---|---|
| Simulated teaching embedding (hashed n-grams) | Voyage AI via `--voyage`, OpenAI `text-embedding-3-small`, or an open-weight model you host | Real meaning-level similarity; new threshold; data leaves your machine unless you self-host |
| Python list + cosine loop | A vector database or a vector column (pgvector, MongoDB Atlas Vector Search, and others) | Fast search over millions of chunks, metadata filters, approximate nearest neighbour indexes |
| `KeywordIndex` (shared words) | BM25 in a search engine, or hybrid keyword + vector search | Better keyword ranking; exact codes like SLA-2 found reliably |
| Paragraph chunking under headings | Chunking by tokens with overlap, or contextual chunk embeddings | Fits long documents; each chunk keeps more surrounding context |
| `template_answer()` | Claude via `--claude`, or any model wrapped as `answer(question, retrieval) -> text` | Real wording; keep `check_answer()` in front of anyone who reads it |
| CSV exports | Read-only HubSpot and Salesforce API pulls on a schedule | Fresh data; you must handle re-embedding, deletes and permissions |

## Customise for your stack

- **Your vocabulary:** add your team's abbreviations and product codes to `ABBREVIATIONS`, and your placeholders to `EMPTY_MARKERS`.
- **What "similar" means:** edit `account_profile()`. Leaving the company name out finds similar situations; adding it finds name matches (that is deduplication, a different job).
- **Your thresholds:** `PLAYBOOK_THRESHOLD`, `DEAL_THRESHOLD`, `DUPLICATE_THRESHOLD`. Pick them on questions you did not use to build anything else.
- **Your k:** `TOP_K`. Three is a teaching default.
- **Your rules in code:** anything a simple field check can decide (blank industry, existing customer, opted out) should be decided in code, as step 12 does for blank industry, not left to retrieval.

## How this runs today (and what production would add)

**Today:** 13 playbook chunks and 14 past deals in memory, a simulated embedding fitted on those same texts, a threshold I chose by looking at the 14 test questions, a template answer, and a checker. Everything is synthetic and runs in well under a second.

**What production would add:**

- **A real embedding model and a vector store.** The teaching embedding only sees shared spellings. It missed Q12 (a "uni undergrad" asking about the student rule) because the words differ. A neural model may catch that; measure it on your own questions before you believe it.
- **Refresh and staleness.** CRM records change daily. Each chunk needs a source id and an updated-at time, a job that re-embeds changed records and removes deleted ones, and answers that show how old the evidence is. One builder on X described reading live CRM records through tools and using vector search only for uploaded documents ([@aakashadev](https://x.com/aakashadev/status/2122983634928025632)); that split is worth considering.
- **Access control per record.** A rep should never retrieve a deal they cannot open in the CRM. Filter by the user's permissions before results reach a model, not after.
- **Bigger, honest evals.** Questions written by the people who will ask them, a held-out set nobody tuned on, hit@k tracked over time, and answer-level checks (lesson 6). My 14 questions and threshold were tuned together, so the numbers flatter the method.
- **Better injection handling.** The pattern list here is short; a rephrased note gets through the label. The real protection is that retrieved text can never trigger an action without the playbook and a person.
- **Logging.** Which chunks were retrieved, their scores and the final answer, for each question, without logging personal data.
