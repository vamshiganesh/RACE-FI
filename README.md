# RACE-FI

Unsupervised rare-pattern preserving clustering for real-time financial fraud detection. This research platform implements **FI-RPPC** (Financial-Impact-Aware Rare Pattern Preserving Clustering), and provides an experiment engine plus an interactive conference dashboard.

## Paper citation

Placeholder until publication:

> [Authors]. "FI-RPPC: Financial-Impact-Aware Rare Pattern Preserving Clustering." IEEE/KDD (to be added).

## Quick start

1. `git clone <repo-url>` (or open this directory in Cursor)
2. `cp .env.example .env` (edit credentials if needed)
3. `docker compose -f docker/docker-compose.yml up --build`
4. (Optional) Download raw datasets: see [`data/README.md`](./data/README.md)
5. Run the experiment from the dashboard: open `http://localhost:5173`

## Team

- (Add team member names here)

## Project structure

Abbreviated tree:

```text
RACE-FI/
  firppc/                 # FI-RPPC research ML core
  data_pipeline/         # preprocessing scripts
  experiments/           # experiment runner + configs
  backend/               # FastAPI + Celery + WebSockets
  frontend/              # React dashboard + visualizations
  tests/                 # unit tests (FI-RPPC correctness)
  docker/                # Dockerfiles + docker-compose
  notebooks/            # reproduction/visualization notebooks
```

## Dataset download

Instructions are in [`data/README.md`](./data/README.md).

## Reproducing paper results

1. Preprocess datasets into `data/processed/` (see `data_pipeline/` scripts).
2. Start PostgreSQL/Redis and the backend with `docker compose`.
3. Run the master runner:
   - `python experiments/run_all.py`
4. Export LaTeX tables:
   - Use the backend `/export-latex` endpoint or the frontend Export page.

## License

MIT. See `LICENSE`.
