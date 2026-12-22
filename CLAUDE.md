# cited-rag

MIT-licensed RAG backend with a Nuxt API playground as its reference client.

## Layout

- `backend/`: Python 3.14 package managed with uv, src layout (`src/cited_rag/`, `tests/`).
- `playground/`: Nuxt 4 + @nuxt/ui reference client managed with pnpm (`app/`, `tests/`).
- `data/`: gitignored. Holds copyrighted PDFs; never commit its contents.

## Checks

Run inside `backend/`. All must pass, with 100% branch coverage.

```bash
uv run ruff check
uv run ruff format --check
uv run mypy src tests
uv run pytest -q --cov=cited_rag --cov-branch --cov-fail-under=100
```

### Playground checks

Run inside `playground/`. All must pass.

```bash
pnpm test
pnpm typecheck
pnpm build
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
