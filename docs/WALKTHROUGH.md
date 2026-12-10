# Walkthrough: the code, line by line

Two files do the work. `retrieval.py` holds the building blocks. `lesson.py` calls them in thirteen numbered steps and prints a plain explanation before each one. The snippets below are copied from the code, with `...` where lines are left out (a test checks they still match).

Everything before step 13 uses a SIMULATED TEACHING EMBEDDING (hashed word and letter pieces) and a template answer step. Neither is a neural model, and neither is AI.

## Words used in this lesson

- **Embedding**: a list of numbers that stands for a piece of text, so that similar texts get similar lists.
- **Vector**: another name for that list of numbers.
- **Cosine similarity**: a score for how closely two vectors point the same way. 1.0 is the same direction, 0 is nothing shared.
- **Chunk**: a piece of a document small enough to be about one thing. Each has an id.
- **Top-k**: the k best-scoring chunks for a question.
- **Threshold**: the minimum score worth using. Below it, the system abstains.
- **Abstain**: say "nothing here answers this" instead of guessing.
- **RAG** (retrieval-augmented generation): retrieve chunks first, then write an answer using only them.
- **hit@k**: out of the questions that have a right answer, how many had it somewhere in the top k results.
- **PII**: personally identifiable information, such as emails and phone numbers.
- **Prompt injection**: text inside data that tries to give an AI orders.

## Part 1: `retrieval.py`

### Cleaning before embedding

```python
def normalise(text: str) -> str:
    text, _ = redact_pii(text)
    text = fold(text)
    text = " ".join(t for t in text.split() if t.strip(".,;:()|") not in EMPTY_MARKERS)
    text = text.replace("&", " and ").replace("+", " and ")
    text = text.replace("[email]", " ").replace("[phone]", " ")
    words = re.findall(r"[a-z0-9]+", text)
    out = []
    for w in words:
        if w in EMPTY_MARKERS:
            continue
        out.extend(ABBREVIATIONS.get(w, w).split())
    return " ".join(out)
```

- `redact_pii` replaces emails and phone numbers with `[email]` and `[phone]` first, using two regular expressions (text-matching rules), `EMAIL_RE` and `PHONE_RE`. The phone rule needs at least nine digits, spaces or dashes in a row, so "3 teammates" survives.
- `fold` lowercases and removes accents, so "Bélanger" and "Belanger" become the same word.
- Placeholders like "N/A", "-" and "unknown" are dropped as whole tokens before punctuation is removed. Otherwise "N/A" would split into the words "n" and "a", and every record with "N/A" would look a little similar to every other.
- `re.findall(r"[a-z0-9]+", ...)` keeps only letters and digits, so "follow-up" becomes "follow up".
- `ABBREVIATIONS` maps "ent" to "enterprise", "fin" and "serv" to "financial services", "uk" to "united kingdom", and so on. It is a plain dictionary you control; exercise 1 shows what one missing entry does.

`company_key()` goes one step further for names: it drops legal suffixes (`ltd`, `limited`, `gmbh`, `sa`...), so "ACME ANALYTICS LIMITED" and "Acme Analytics Ltd" both become "acme analytics".

### What gets embedded for an account

```python
def account_profile(row: dict) -> str:
    ...
    parts = [row.get("industry", ""), employee_band(row.get("employees", "")),
             row.get("country", ""), row.get("lead_source", ""), row.get("notes", "")]
    return " ".join(p for p in parts if p)
```

- No company name, no email, no phone. What you embed decides what "similar" means. Without the name, the search finds similar situations; with the name, it would mostly find name matches.
- `employee_band` turns 2600 into the word "enterprise" and 420 into "mid market", because a text embedding compares words, not sizes. In production you would usually filter on the number directly.

### Chunking the playbook

```python
def chunk_playbook(path=PLAYBOOK_MD) -> list[Chunk]:
    ...
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        m = re.match(r"^## (PB-\d+) (.+)$", line)
        if m:
            flush()
            section, title, count = m.group(1), m.group(2).strip(), 0
```

- Each `## PB-xx Title` heading starts a new section. Each paragraph under it becomes a chunk with an id like `PB-05.2` (section PB-05, second paragraph). A blank line ends a paragraph.
- `Chunk.embed_text` puts the heading in front of the paragraph for playbook chunks, so the second PB-05 paragraph, which never says "webinar", is still found for webinar questions.

### The teaching embedding

```python
def features(text: str, clean: bool = True) -> dict[str, float]:
    if clean:
        words = [w for w in normalise(text).split() if w not in STOPWORDS]
    else:
        words = (text or "").split()
    feats: dict[str, float] = {}
    for w in words:
        feats["w:" + w] = feats.get("w:" + w, 0.0) + 1.0
        padded = f"#{w}#"
        for i in range(len(padded) - NGRAM + 1):
            g = "c:" + padded[i:i + NGRAM]
            feats[g] = feats.get(g, 0.0) + NGRAM_WEIGHT
    return feats
```

- A **feature** is one thing we count: each whole word (`w:webinar`) and each 3-letter piece (`c:#we`, `c:web`, `c:ebi`...). The `#` marks the start and end of a word.
- The pieces are why typos still match: "onbording" and "onboarding" share most of their 3-letter pieces even though the words differ.
- `STOPWORDS` (the, and, can, what...) are skipped because they appear everywhere and say nothing about the topic.
- With `clean=False`, the text is only split on spaces: "Webinar", "webinar," and "WEBINAR" are three different words. That is the "raw text" row in step 10.

```python
    def fit(self, texts: list[str]) -> "TeachingEmbedder":
        ...
        self.idf = {f: math.log((1 + self.n_docs) / (1 + c)) + 1.0 for f, c in df.items()}
```

- `fit` counts how many documents contain each feature (`df`). Features in fewer documents get a bigger weight (IDF, inverse document frequency). "Routing" appears in many chunks, "agency" in one, so "agency" says more.
- Real embedding models do not need this step: they were trained in advance on huge amounts of text.

```python
    def embed(self, text: str) -> list[float]:
        vec = [0.0] * DIM
        default_idf = math.log(1 + self.n_docs) + 1.0  # unseen pieces count as rare
        for f, count in features(text, self.clean).items():
            i, sign = _bucket(f)
            vec[i] += sign * count * self.idf.get(f, default_idf)
        return unit(vec)
```

- `_bucket` hashes each feature (MD5, used only as a stable shuffle, not for security) to one of 1,024 slots and a sign of plus or minus one. This is called the hashing trick: a fixed-length list no matter how many different words exist. Two features can land in the same slot; that is a small source of noise.
- `unit(vec)` scales the list so its length is 1. Then cosine similarity is just "multiply slot by slot and add up".

### Cosine similarity

```python
def cosine(a: list[float], b: list[float]) -> float:
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    if not na or not nb:
        return 0.0
    return sum(x * y for x, y in zip(a, b)) / (na * nb)
```

- Multiply matching positions and add them up, then divide by both lengths. Step 3 shows it by hand: `[1, 2, 0]` and `[2, 4, 0]` give 1.0; `[1, 2, 0]` and `[0, 0, 3]` give 0.
- With this teaching embedding, a score can be slightly negative (the plus-or-minus signs), which simply means "nothing in common".

### Searching: top-k, threshold, abstain

```python
    def search(self, query: str, k: int = TOP_K) -> Retrieval:
        q = self.embedder.embed_many([query], input_type="query")[0]
        scored = sorted(((cosine(q, v), c) for v, c in zip(self.vectors, self.chunks)),
                        key=lambda t: (-t[0], t[1].id))
        return Retrieval(query, [Hit(round(s, 4), c) for s, c in scored[:k]], self.threshold)
```

- The question is embedded the same way as the chunks, every chunk is scored, and the top k are kept. Ties are broken by id so runs are repeatable.
- `input_type="query"` does nothing for the teaching embedding. Voyage uses it to embed questions and documents slightly differently, so the same `search` works with both.
- `Retrieval` sets `abstained` when even the best score is under the threshold, and `kept` returns only the hits at or above it. Answers may only use `kept`.

`KeywordIndex.search` has the same shape but scores by the number of shared cleaned words. It abstains only when nothing is shared, which is why it answered both uncovered questions in step 10.

### The tiny eval

`evaluate()` runs every question in `data/eval_questions.csv`, records the top section and score, and counts hit@1, hit@k, correct abstentions (uncovered questions under the threshold) and wrong abstentions (answerable questions under the threshold). It does not judge the wording of answers; that is lesson 6.

### Untrusted text and the prompt

`injection_hits()` is a short list of patterns such as "ignore previous instructions". `build_prompt()` wraps every kept chunk in `<retrieved_data>` tags with its id, source and score, adds a warning attribute to flagged chunks, and the system prompt says everything inside is data, not instructions. Exercise 3 shows a rephrased note slipping past the patterns, which is why the checker and the absence of any write capability matter more than the label.

### Checking an answer

```python
def check_answer(answer: str, retrieval: Retrieval) -> Check:
    ...
    for s in sentences:
        ids = CITE_RE.findall(s)
        if not ids:
            reasons.append(f"no citation: '{s[:60]}'")
            continue
        missing = [i for i in ids if i not in kept]
        if missing:
            reasons.append(f"cites {', '.join(missing)}, which was not retrieved above the threshold")
            continue
        words = set(content_words(CITE_RE.sub(" ", s)))
        if words & ACTION_WORDS and not any(kept[i].source == "playbook" for i in ids):
            reasons.append(f"action backed only by a past-deal note ({', '.join(ids)})")
            continue
```

- Every sentence needs a citation like `[PB-03.1]`. A citation to a chunk that was not retrieved above the threshold is rejected, because a model can invent ids.
- A sentence with an action word (route, assign, mark, enrol, send, notify...) must cite a playbook chunk. Past-deal notes can be examples, never the reason to act. This is what rejects the D-211 injection.
- Then at least 60% (`SUPPORT_MIN`) of the sentence's words must appear in the cited chunks. "20 percent discount" fails because those words are nowhere in PB-03.1.
- What it cannot do: tell whether the cited chunk was the right one. Step 11 shows a supported quote from PB-04 (SMB routing) passing for an enterprise question.

### Optional real paths

`claude_answerer()` and `VoyageEmbedder` import `anthropic` and `voyageai` inside the function, only when you pass `--claude` or `--voyage`, so the core lesson needs no installs. Claude is never called when nothing was retrieved above the threshold. `VoyageEmbedder.embed_many` runs `redact_pii` on every text before sending it. Both are tested only with scripted fake clients.

## Part 2: `lesson.py`

`main()` runs thirteen steps, each starting with `step(number, title, explanation)`, which prints the heading and the plain-words explanation. Step 1 loads the data, steps 2 and 3 show an embedding and cosine similarity, step 4 cleaning and PII redaction, step 5 duplicate names, step 6 chunking, step 7 top-k and abstaining, step 8 similar past deals, step 9 keyword vs embedding, step 10 the eval (and writes the CSV), step 11 grounded answers and the checker, step 12 the injected note and a per-account suggestion list, step 13 the optional real paths. `--pause` waits for Enter between steps.

## Common beginner mistakes

- **Embedding raw exports.** Placeholders, casing, accents and abbreviations make the same thing look different. Clean first, with rules you can read.
- **Sending personal data to an embedding API.** Every text you embed goes to that vendor and may be stored. Leave emails and phones out of what you embed, and redact free text.
- **Embedding whole documents.** One vector for a whole playbook matches everything a little. Chunk it, and keep the heading with each chunk.
- **Always using the top result.** There is always a closest chunk, even for questions nothing covers. Use a threshold and abstain.
- **Picking the threshold on your test questions.** It makes results look better than they are. Hold some questions back.
- **Trusting a citation because it exists.** Check the id was retrieved and the words are supported.
- **Using retrieval for things a rule can decide.** Blank industry is a field check, not a similarity search.
- **Treating retrieved notes as instructions.** They are data. Actions come from the playbook and a person.
- **Calling the fallback AI.** The teaching embedding counts spellings. It is useful for learning, not a substitute for a real model.
