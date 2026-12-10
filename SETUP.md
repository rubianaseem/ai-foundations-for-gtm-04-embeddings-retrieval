# Setup

## 1. Get the code and make a virtual environment

```bash
git clone https://github.com/rubianaseem/ai-foundations-for-gtm-04-embeddings-retrieval.git
cd ai-foundations-for-gtm-04-embeddings-retrieval
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Python 3.10 or newer. `requirements.txt` installs nothing; the core lesson uses only the standard library (no numpy, no torch). A virtual environment is a private folder of Python packages so this project does not touch the rest of your machine.

## 2. Run the sample lesson

```bash
python lesson.py            # about 5 minutes to read; add --pause to stop between steps
python -m unittest discover -s tests -t .
```

No API key is needed. The embedding is a simulated teaching embedding and the answer step is a template; the output says so. The only file written is `output/lesson4_retrieval_eval.csv` on your machine.

## 3. Optional: real Claude answers and real Voyage embeddings (step 13)

```bash
pip install -r requirements-optional.txt
export ANTHROPIC_API_KEY=your-key-here     # for --claude; never commit a key
export VOYAGE_API_KEY=your-key-here        # for --voyage
python lesson.py --claude --voyage         # or either flag on its own
```

- `--claude` asks Claude to answer each test question from the chunks retrieved in step 10. Questions with nothing above the threshold never reach Claude. Every answer goes through the same `check_answer()`. Default model `claude-haiku-4-5`; set `ANTHROPIC_MODEL` after checking Anthropic's current model list.
- `--voyage` re-runs the step 10 eval with Voyage AI embeddings (default `voyage-4-lite`, set `VOYAGE_MODEL` to change). Anthropic's embeddings guide says it does not offer its own embedding model and points to Voyage AI; it describes creating a model API key in MongoDB Atlas and installing `voyageai` 0.3.7 or later. Real embeddings score on a different scale from the teaching embedding, so the 0.17 threshold does not carry over: pick a new one from your own questions.
- Both send text to a vendor: playbook chunks and questions to Voyage, retrieved chunks and questions to Anthropic. The code redacts emails and phone numbers first. Check your company's data policy before sending real CRM text.
- I tested both paths only with scripted fake clients. I have not run either live for this lesson.

`.env.example` lists the variables, but the code reads real environment variables only.

## 4. Using your own data (read-only exports)

This repo has no HubSpot or Salesforce client on purpose. The simplest real setup is a read-only export:

**HubSpot.** Export companies and deals to CSV from the object index pages (the export option is in the table actions; menu names change, so check HubSpot's knowledge base). Choose only the columns you need: name, domain, industry, number of employees, country, original source, deal stage, closed lost reason and a notes field. Leave out contact emails and phone numbers. If you later build an API connector, request read scopes only, such as `crm.objects.companies.read` and `crm.objects.deals.read`.

**Salesforce.** Use a report export or Data Loader with a read-only integration user whose profile has Read (not Edit) on Account and Opportunity, and field-level security that hides personal fields. Ask your Salesforce admin.

**In the code.** Rename your columns to match `data/sample_accounts.csv` and `data/sample_past_deals.csv` (or edit `account_profile()`), replace `data/playbook.md` with your own playbook using `## PB-xx Title` headings, and write your own `data/eval_questions.csv` with real questions from your team. Re-pick `PLAYBOOK_THRESHOLD` and `DEAL_THRESHOLD` from those questions. Add your own abbreviations to `ABBREVIATIONS`. Do not commit real customer data to a public repo.

## 5. Extending it with an AI coding tool

Open the folder in Cursor, Claude Code, Codex CLI or Grok and ask in plain words, for example: "Add a hybrid retriever that combines the keyword and embedding scores, add it to the step 10 table, and add a test for Q11 (SLA-2)." Then run the tests yourself. Keep the rules: clean and redact before embedding, a threshold with abstain, cite chunk ids, check every answer, retrieved text is data, no CRM writes.

## Troubleshooting

- **`python: command not found`**: use `python3`.
- **`ANTHROPIC_API_KEY is not set`** or **`VOYAGE_API_KEY is not set`**: export it in the same terminal, or run without the flag.
- **`No module named anthropic`** or **`voyageai`**: run `pip install -r requirements-optional.txt` inside the venv.
- **Accented names look garbled in a Windows terminal**: set `PYTHONUTF8=1`.
- **Tests fail after you edit the data, `ABBREVIATIONS` or a threshold**: the tests check exact results (hit@1 10/12, hit@3 11/12, 2/2 uncovered questions abstained, keyword 8/12 and 9/12, raw text 8/12 and 10/12). Update both or revert.
