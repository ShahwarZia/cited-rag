# cited-rag

Many RAG demos hide retrieval and verification behind a heavy framework, let the model invent page
numbers, or rely on vector search alone, which can miss exact technical terms. `cited-rag` is an
MIT-licensed, framework-free RAG engine in Python on Supabase Postgres and `pgvector`. It fuses
vector and full-text search in SQL with Reciprocal Rank Fusion (RRF), checks every inline page
citation in deterministic code, and comes with a FastAPI HTTP API, a CLI and a Nuxt 4 API
Playground as its reference client.

## Demo

One of the benchmark questions, asked through the CLI from `backend/` with the three benchmark papers
ingested:

```bash
uv run cited-rag ask "How many bits do the UUIDs used as keys and values have?" --json
```

```jsonc
{
  "grounded": true,
  "answer": "The UUIDs used as keys and values are 128-bit.",
  "citations": [
    {
      "source_id": "S1",
      // also chunk_id, document_id, source_type, char_start and char_end
      "filename": "lost_in_the_middle_2024.pdf",
      "page_number": 6,
      "quote": "All keys and values are 128-bit UUIDs.",
      "quote_verified": true
    }
  ],
  "dropped_citations": 0,
  "mode": "hybrid",
  "retrieved_count": 5,
  "model": "qwen3.5:4b"
}
```

`POST /ask` returns the same `AskResponse`. `filename` and `page_number` come from the retrieved
chunk, never from the model. `quote_verified` is true only when code finds the quote in that chunk,
ignoring case and extra whitespace.

This is real output from a local run on a CPU; only the fields named in the comment are left out. The
answer has no inline `[S1]` marker, because small models sometimes skip it. The citation is still
checked and returned, and the Playground shows it as a link below the answer.

To connect your own frontend, start with [`playground/README.md`](playground/README.md).

## How a run works

![One run in 14 numbered steps: upload a PDF (1 to 5), ask a question (6 to 13), check the source (14). Purple steps are this repo's code, green steps are you, Ollama or Supabase.](docs/how-a-run-works.svg)

The local models run in three steps only: they embed the chunks (3) and the question (7), and write the
answer (11). Code does the rest: chunking ([`chunking.py`](backend/src/cited_rag/chunking.py), 2), the
hybrid search ([`queries.py`](backend/src/cited_rag/store/queries.py), 8), the prompt
([`prompts.py`](backend/src/cited_rag/rag/prompts.py), 10) and the citation check
([`verify.py`](backend/src/cited_rag/rag/verify.py), 12). The filename and page of a citation come from
the database (9), never from the model.

## Architecture

```mermaid
flowchart LR
    subgraph built["Built"]
        playground["Nuxt 4 API Playground<br/>playground/"]
        api["FastAPI HTTP API"]
        cli["CLI<br/>cited-rag"]
        evals["Eval harness<br/>cited-rag-eval"]
        service["RagService<br/>escapes untrusted source text,<br/>removes invalid [S1] markers,<br/>refuses without a valid citation"]
        ingestion["PDF ingestion<br/>pdfplumber, x_tolerance_ratio=0.1,<br/>single-page chunks with<br/>char_start and char_end"]
        embedder["Embedder Protocol<br/>Ollama nomic-embed-text"]
        store["ChunkStore Protocol<br/>Supabase Postgres: pgvector HNSW,<br/>GIN full-text search, SQL RRF"]
        chat["ChatModel Protocol<br/>Ollama qwen3.5:4b"]
        files["FileStore Protocol<br/>LocalFileStore in data/uploads/"]
    end

    subgraph future["Reserved future slots"]
        buddy["Research Buddy UI"]
        coursecraft["CourseCraft client"]
        mcp["MCP server adapter"]
        sources["Non-PDF chunks<br/>note, branch_summary"]
        claude["Claude cloud ChatModel"]
        storage["Supabase Storage FileStore"]
    end

    playground --> api
    api --> service
    cli --> service
    evals --> service
    service --> ingestion
    service --> embedder
    service --> store
    service --> chat
    service --> files

    buddy -.-> api
    coursecraft -.-> api
    mcp -.-> service
    sources -.-> store
    claude -.-> chat
    storage -.-> files
```

`RagService` runs both flows: ingesting a PDF (extract, chunk, embed, store) and answering a question
(embed, search, generate, verify). Dashed lines are slots that are planned but not built. The
database schema already accepts the `note` and `branch_summary` source types.

## Quickstart

You need:

- Python 3.14 and [uv](https://docs.astral.sh/uv/)
- Node.js and [pnpm](https://pnpm.io/) for the playground (CI runs Node 26)
- A [Supabase](https://supabase.com/) Postgres database with `pgvector`. Use the
  [Session pooler](https://supabase.com/docs/guides/database/connecting-to-postgres) URI, which works
  over IPv4. The direct connection uses IPv6 by default.
- [Ollama](https://ollama.com/) with both models: `ollama pull nomic-embed-text` and
  `ollama pull qwen3.5:4b`

Copy the example settings, then set `DATABASE_URL` in `.env`:

```bash
cp .env.example .env
```

Start the backend. It creates its tables on first start:

```bash
cd backend && uv sync --locked --dev && uv run uvicorn cited_rag.api:app --reload
```

Start the playground in a second terminal:

```bash
cd playground && pnpm install && pnpm dev
```

Open http://localhost:3000, the origin that the default `CORS_ORIGINS` allows. Interactive OpenAPI
docs are at http://127.0.0.1:8000/docs, and the endpoint guide is in
[`playground/README.md`](playground/README.md).

The CLI also runs from `backend/`:

```bash
uv run cited-rag ingest paper.pdf
uv run cited-rag list
uv run cited-rag ask "Your question" --mode hybrid --top-k 5
uv run cited-rag delete <document-id>
```

To rerun the benchmark:

```bash
uv run cited-rag-eval
```

It downloads the three papers on first use and overwrites `evals/results.json` unless you pass
`--output`. Add `--qa-modes none` to skip the slow Q&A part. After changing extraction or chunking,
delete the papers from the store first, because known files are not ingested again.

## Tech Stack

| Area | Tools |
| --- | --- |
| Language | Python 3.14, managed with uv |
| PDF extraction | `pdfplumber` >=0.11.11 |
| Validation and settings | Pydantic v2 >=2.14.4, `pydantic-settings` >=2.16.4 |
| HTTP client | `httpx` >=0.29.0 |
| Database | Supabase Postgres, `pgvector` >=0.5.1, `psycopg` 3 >=3.3.10 with its `pool` extra (`psycopg-pool`) |
| HTTP API | FastAPI >=0.168.3, Uvicorn >=0.58.0 |
| Local models | Ollama with `nomic-embed-text` (768 dimensions) and `qwen3.5:4b` |
| Playground | Nuxt ^4.7.1, `@nuxt/ui` ^4.13.3, `pdfjs-dist` ^6.5.438, Vitest ^5.1.2 |
| CI | GitHub Actions pinned to commit SHAs with `contents: read`; ruff, strict mypy, and pytest at 100% branch coverage |

## Evaluation & Measured Results

The benchmark is frozen in the repo:

- [`evals/corpus.json`](evals/corpus.json): three CC BY 4.0 papers from the ACL Anthology, 54 pages in
  total.
- [`evals/questions.json`](evals/questions.json): 18 labeled questions (7 lexical, 8 semantic,
  3 unanswerable).
- [`evals/results.json`](evals/results.json): the measured results, with a record for every question.

It ran with `top_k=5`, `rrf_k=60`, `nomic-embed-text` and `qwen3.5:4b` (`think: false`,
`num_ctx=8192`) on a CPU-only Ryzen 5 5500U with Supabase Postgres.

### Retrieval before and after the extraction and search fixes

Recall@5 is the share of the 15 answerable questions with an expected page in the top 5. The After
rows come from `evals/results.json`. The Before rows come from the same benchmark run before
[PR #9](https://github.com/ShahwarZia/cited-rag/pull/9), and that report is not in the repo.

| Run | Mode | Recall@5 | Lexical | Semantic | MRR@5 | Median ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Before | `vector` | 73.3% | 71.4% | 75.0% | 0.500 | 146.4 |
| Before | `keyword` | 0.0% | 0.0% | 0.0% | 0.000 | 86.7 |
| Before | `hybrid` | 73.3% | 71.4% | 75.0% | 0.500 | 141.3 |
| After | `vector` | 73.3% | 100.0% | 50.0% | 0.606 | 150.7 |
| After | `keyword` | 73.3% | 100.0% | 50.0% | 0.530 | 88.6 |
| After | `hybrid` | 80.0% | 100.0% | 62.5% | 0.563 | 148.3 |

### Grounded Q&A

These are 36 generations on the CPU: 18 questions in two modes. Of the 15 answerable questions,
Grounded is the share that got an answer, and page citation accuracy is the share that cited an
expected page. Quotes verified is the share of cited quotes found verbatim in their chunk.

| Mode | Grounded | Page citation accuracy | Quotes verified | Refusal accuracy | Dropped citations | Median s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `vector` | 53.3% | 53.3% | 20.0% | 100.0% | 0 | 46.75 |
| `hybrid` | 40.0% | 40.0% | 33.3% | 100.0% | 0 | 39.43 |

Failed asks: vector 0/18, hybrid 0/18

### What the numbers show

- **The first baseline exposed two bugs.** `pdfplumber`'s default `x_tolerance=3` glued words
  together: 18 to 39% of the letters in the three papers sat in runs of more than 20 letters.
  `websearch_to_tsquery` required every question word, so keyword search found nothing and `hybrid`
  scored the same as `vector`. Fixing both (`x_tolerance_ratio=0.1`, and OR matching with
  `plainto_tsquery` and `ts_rank`) raised keyword Recall@5 from 0.0% to 73.3% and `hybrid` from 73.3%
  to 80.0%. Semantic recall dropped over the same change, from 75.0% to 50.0% for `vector` and to
  62.5% for `hybrid`.
- **Answers cite the right page.** Every citation in the 8 `vector` and 6 `hybrid` answers pointed to
  an expected page. All 3 unanswerable questions were refused in both modes, and so was every
  question whose expected page was not retrieved. No ask failed and no citation was dropped.
- **The 4B model often refuses even with the right page in its context.** It refused 3 of the 11
  questions where `vector` had retrieved an expected page, and 6 of 12 for `hybrid`. Rank does not
  explain the gap between the modes: on the 3 questions only `vector` answered, `hybrid` also had an
  expected page at rank 1. There are two likely reasons for the refusals. Recall is scored per page,
  so the retrieved chunk may miss the answer. Two-column lines are also interleaved in the extracted
  text, which can break verbatim quotes too (2 of 10 verified for `vector`, 2 of 6 for `hybrid`). The
  report stores no answer text, so neither is confirmed.
- **The set is small.** With 15 answerable and 3 unanswerable questions, one question moves recall by
  6.7 percentage points and refusal accuracy by 33.3. The Q&A numbers come from one run per mode.
  Treat this as a deterministically scored regression baseline for future CI evals, not a statistical
  benchmark.

### Corpus attribution

The three papers are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The
eval command downloads them from the ACL Anthology; this repo does not redistribute them.

- Vladimir Karpukhin, Barlas Oguz, Sewon Min, Patrick Lewis, Ledell Wu, Sergey Edunov, Danqi Chen,
  Wen-tau Yih.
  [Dense Passage Retrieval for Open-Domain Question Answering](https://aclanthology.org/2020.emnlp-main.550.pdf).
  EMNLP 2020.
- Tianyu Gao, Howard Yen, Jiatong Yu, Danqi Chen.
  [Enabling Large Language Models to Generate Text with Citations](https://aclanthology.org/2023.emnlp-main.398.pdf).
  EMNLP 2023.
- Nelson F. Liu, Kevin Lin, John Hewitt, Ashwin Paranjape, Michele Bevilacqua, Fabio Petroni, Percy
  Liang.
  [Lost in the Middle: How Language Models Use Long Contexts](https://aclanthology.org/2024.tacl-1.9.pdf).
  TACL 2024.

## Limitations

- **Two-column PDFs.** `pdfplumber` still interleaves the lines of two-column pages. That can break
  verbatim quotes and makes the text harder for a small model to read.
- **Small benchmark.** The 18 questions are a deterministically scored regression baseline, not a
  broad statistical benchmark.
- **One search per question.** A question that depends on a concept it does not name, explained on a
  distant page, needs multi-step agentic retrieval. That is not built.
- **Simple full-text queries.** Search matches any question word, so `"quoted phrase"` and `-excluded`
  have no special meaning. Very long queries exceed Postgres's stack depth limit and fail with a
  `StoreError`.
- **Slow on a CPU.** With a local 4B model, the median answer took about 39 to 47 seconds.
- **Local PDF storage.** `LocalFileStore` keeps PDFs on one machine's disk, not in cloud object
  storage.
- **Supabase free tier.** Free projects
  [pause after about a week of low activity](https://supabase.com/docs/guides/platform/free-project-pausing).

## Key Decisions & Trade-offs

- **Framework-free core.** Importing `cited_rag` loads no FastAPI, API, CLI or config code, and a
  [subprocess test](backend/tests/test_api.py) enforces that. New clients or an MCP adapter can import
  the core directly. The cost is that the prompt, search and verification code is maintained here
  instead of coming from a library.
- **`pdfplumber` over PyMuPDF.** `pdfplumber` is MIT-licensed, while PyMuPDF is AGPL-3.0 or commercial.
  The font-scaled `x_tolerance_ratio=0.1` fixed the glued words. Chunks stay on one page, end at a
  paragraph, sentence, line or word boundary, and keep exact `char_start` and `char_end` offsets.
  Two-column pages remain the weak spot.
- **Four `typing.Protocol` boundaries.** `Embedder`, `ChatModel`, `ChunkStore` and `FileStore` are
  separate, so the chat model or the file storage can change without re-embedding or touching the
  core. A new embedding model does need re-embedding, and the schema is fixed at 768 dimensions.
- **OR matching for full-text search.** `websearch_to_tsquery` required every question word, so one
  missing word hid a chunk. `plainto_tsquery` returns a plain AND list that the
  [SQL](backend/src/cited_rag/store/queries.py) rewrites to OR. `ts_rank` then adds a capped score per
  distinct word, where `ts_rank_cd` would only count occurrences. The cost is losing phrase and
  exclusion operators.
- **Hard citation gate, soft quote check.** [`verify.py`](backend/src/cited_rag/rag/verify.py) drops
  any citation whose `source_id` matches no retrieved chunk, and turns an answer with no valid
  citation left into a refusal. A quote that is not found only sets `quote_verified: false`, because
  extraction noise can break a correct quote. Inline markers such as `[S1]` are removed when they match
  no kept citation, and answers without markers still work.
- **An API Playground, not a product UI.** The Nuxt 4 app in `playground/` shows how a client uses the
  API. Its integration code is three framework-free files to copy into any frontend:
  [`app/types/api.ts`](playground/app/types/api.ts),
  [`app/utils/apiClient.ts`](playground/app/utils/apiClient.ts) and
  [`app/utils/citations.ts`](playground/app/utils/citations.ts). The cost is that it stays a demo, with
  no accounts or access control.
