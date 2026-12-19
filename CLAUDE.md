# cited-rag

MIT-licensed RAG backend. A web frontend comes later.

## Layout

- `backend/`: Python 3.14 package managed with uv, src layout (`src/cited_rag/`, `tests/`).
- `web/`: frontend, planned for PR 7. Does not exist yet.
- `data/`: gitignored. Holds copyrighted PDFs; never commit its contents.

## Checks

Run inside `backend/`. All must pass, with 100% branch coverage.

```bash
uv run ruff check
uv run ruff format --check
uv run mypy src tests
uv run pytest -q --cov=cited_rag --cov-branch --cov-fail-under=100
```

## Modularity

- One responsibility per file.
- The core package is decoupled from FastAPI: core modules never import it.
- Model providers sit behind `typing.Protocol` interfaces.

## Editing

Create and change files only with the edit tools (Write/Edit), never with shell redirection,
heredocs or `sed`. Generated files such as `uv.lock` come from their own tool.

## Git

Never commit, push, or open PRs.
