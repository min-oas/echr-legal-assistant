# ECHR Legal Assistant

A retrieval-augmented generation (RAG) system that answers questions about the case law of
the European Court of Human Rights and shows the source passages behind every answer.

Questions are asked in Greek, the corpus is in English, and answers come back in Greek with
the original English passages displayed alongside them, so that a user can verify rather
than trust.

Built as my BSc thesis at the Department of Informatics, University of Piraeus (2025–26).

---

## What problem this addresses

Keyword search over case law misses judgments that decide the same question in different
words. Asking a language model directly is worse: in a legal setting it produces confident
references to cases that do not exist.

This system sits between the two. It retrieves the passages most semantically similar to the
question first, then answers from them, and shows the user what it retrieved.

---

## Architecture

```
Greek question
     │
     ├─► translation chain (gpt-4o-mini)  ──►  English query
     │
     ├─► OpenAI text-embedding-3-small    ──►  query vector
     │
     ├─► FAISS similarity search (k = 7)  ──►  7 passages + distances
     │
     └─► answer chain (gpt-4o-mini, T=0)  ──►  Greek answer + source panel
```

**Why translate instead of using a multilingual embedding model.** The embedding model does
not guarantee that the same concept expressed in Greek and in English lands in the same
region of the vector space; that property requires training on parallel corpora. Translating
the query preserves the quality of the English index and avoids rebuilding it. The cost of
that choice is one extra model call per question and some loss of precision on Greek legal
terms of domestic origin, which is documented in the evaluation.

---

## Corpus

| | |
|---|---|
| Source | [LexGLUE](https://huggingface.co/datasets/lex_glue), `ecthr_a` subset |
| Cases | 9,000 |
| Chunks after splitting | 123,564 |
| Splitter | `RecursiveCharacterTextSplitter`, size 1000, overlap 200 |
| Embeddings | `text-embedding-3-small` |
| Vector store | FAISS (flat index) |

The corpus is heavily imbalanced, and this matters for the results. Article 6 (fair trial)
accounts for 4,704 cases (52.3%), while Article 11 (freedom of assembly) appears in 110
(1.2%) and Article 9 in 41 (0.5%). The imbalance is not a defect of the dataset — it mirrors
the Court's actual caseload — but it means retrieval quality varies sharply by article.

One limitation is structural: the dataset carries the **facts** of each case, not the Court's
reasoning, and it does not preserve official case identifiers. Sources therefore link to the
HUDOC front page rather than to the specific judgment.

---

## Evaluation

`run_evaluation.py` reproduces the exact chain used by the app — same index, same prompts,
same `k`, `temperature=0` — without loading Streamlit, and runs each query three times.

Thirteen queries across four categories: general principle, conditions of restriction,
comparative questions requiring synthesis across articles, and out-of-scope controls that the
system should refuse.

### Results

| Measure | Result |
|---|---|
| Relevant passages retrieved | 3.9 of 7 on average (56%) |
| Answers fully grounded in retrieved context | 3 of 10 (30%) |
| Answers partly grounded | 6 of 10 |
| Unique cases among 7 retrieved passages | 5.6 on average |
| Out-of-scope refusals triggered | 3 of 3 |

### What the numbers mean

**Retrieval works without lexical overlap.** On the question about reasonable trial length,
none of the technical phrases in the retrieved passages appeared in the user's query.

**Faithfulness is the real weakness, and the cause is the corpus, not the model.** Only 30% of
answers were fully supported by the passages that produced them. The deviation is systematic:
the part of each answer that *is* grounded concerns the application of a principle to facts,
and the part that is not is the abstract statement of the principle itself. The corpus holds
case facts, so the model finds examples of a rule being applied but never the rule, and
completes it from parametric memory. The claims were usually correct and consistently
unverifiable — which, where the citation is the point, is the failure that matters.

The 30% figure is a conservative lower bound: the grading sheet stored the first 430
characters of each passage rather than the full 1000, so some claims judged unsupported may
appear in the untruncated text.

**Faithfulness and correctness are separate properties.** The most instructive failure came on
restrictions on demonstrations. The system listed the three conditions correctly — legality,
legitimate aim, necessity in a democratic society — but attributed them to Article 21 of the
ICCPR instead of Article 11 of the Convention, because one retrieved passage quoted a UN
Human Rights Committee decision verbatim. The answer was entirely faithful to its context and
wrong for the system's purpose. Stricter grounding would not have fixed it: grounding
guarantees the model does not invent, not that it reasons inside the right legal framework.
It is not a coincidence that this happened on Article 11, the article represented by only 110
cases.

**Distance separates in-domain from out-of-domain questions.** Nearest-passage distance ranged
0.628–0.912 for legal queries and 0.913–1.109 for the controls. A threshold around 0.95 would
reject clearly unrelated results without touching the legal ones. The distributions overlap,
so it would work as an indicator rather than a filter.

**The refusal mechanism works for the wrong reason.** All three out-of-scope controls were
refused, but the prompt judges whether the *question* is legal, not whether the retrieved
passages are adequate. On the minimum-wage control the system still retrieved seven passages
from seven different cases; the model simply declined to use them. A legal question outside
the corpus would not trigger the mechanism at all.

---

## Known limitations

1. **Corpus coverage.** The system cannot retrieve what it does not contain.
2. **Translation loss.** Greek legal terms of domestic origin do not map cleanly onto
   Convention concepts, and a more general translation degrades retrieval.
3. **Fragmented reasoning.** Chunking can separate a conclusion from its premises.
4. **Wrong legal instrument.** See the Article 21 case above.
5. **No temporal validity.** Nothing marks a judgment as superseded.
6. **Redundant retrieval.** Adjacent paragraphs of one judgment have similar vectors, so on
   average 1.4 of the 7 passages come from a case already represented.

## Next steps

- Strict grounding prompt with per-claim citation, and re-measurement of faithfulness
- Similarity threshold as an insufficiency signal
- Hybrid retrieval (BM25 + dense) for exact article numbers and terms of art
- MMR or a per-case cap to diversify results
- Structure-aware chunking that separates facts from the Court's assessment
- Enriching the corpus with the Convention text and the Court's own case-law guides

---

## Running it

```bash
pip install -r requirements.txt
cp .env.example .env          # then put your OpenAI key in it
python createdb_new.py        # builds the FAISS index — slow, and costs money
streamlit run app.py
```

To reproduce the evaluation:

```bash
python run_evaluation.py      # writes evaluation_raw.csv, .json and evaluation_grading.md
```

**The FAISS index is not in this repository.** It is several hundred megabytes, well beyond
what GitHub accepts, so it has to be built locally with `createdb_new.py`. Building it calls
the OpenAI embeddings API once per batch of 100 chunks, with checkpointing, so an interrupted
run resumes where it stopped.

## Files

| File | What it does |
|---|---|
| `app.py` | Streamlit interface: chat sessions, retrieval, source panel |
| `createdb_new.py` | Downloads LexGLUE, chunks it, embeds it, writes the FAISS index |
| `process_data.py` | Earlier path: cleans raw HTML judgments before chunking |
| `run_evaluation.py` | Reproduces the chain headlessly and measures it |
| `make_figures.py` | Generates the figures used in the thesis |
| `evaluation_raw.csv/.json` | Automatic measurements per query |
| `evaluation_grading.md` | Manual grading sheet produced by the evaluation run |

## Licence

MIT.
