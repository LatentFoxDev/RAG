# ResearchAgent

Use Simplified Chinese for product copy and documentation. Work only inside this project. Preserve sibling projects and existing user data. Do not log API credentials. Keep production responses distinct from explicitly labelled demo fixtures. Every citation must reference stored source text; absence of an API key must never silently produce invented research.

Architecture: Python FastAPI backend, SQLite persistent storage, LangGraph research orchestration, React/TypeScript frontend. Default host is 127.0.0.1. No arbitrary shell execution from model output. Validate all model outputs and scope all data to a project.

Required checks: pytest (including deterministic mocked model/provider integration tests), ruff, frontend typecheck/build, browser end-to-end tests. Use separate temporary data directories for tests. Never use production data for test cleanup.
