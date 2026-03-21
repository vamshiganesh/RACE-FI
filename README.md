# 🛡️ RACE-FI: Real-time Adaptive Clustering & Evaluation for Financial Impact

![GitHub License](https://img.shields.io/github/license/user/repository?style=flat-square&color=yellow)
![Python Version](https://img.shields.io/badge/Python-3.11-blue?style=flat-square&logo=python)
![Node JS](https://img.shields.io/badge/Node-18+-green?style=flat-square&logo=node.js)
![Docker](https://img.shields.io/badge/Docker-Enabled-blue?style=flat-square&logo=docker)

**RACE-FI** is an advanced research platform for unsupervised financial fraud detection. It implements the **FI-RPPC** (Financial-Impact-Aware Rare Pattern Preserving Clustering) algorithm, specifically engineered to detect high-value fraudulent transactions while preserving rare but critical patterns in financial datasets.

---

## 📝 Paper Citation

*If you use this software in your research, please cite our official paper (placeholder until publication):*

> [Authors]. "FI-RPPC: Financial-Impact-Aware Rare Pattern Preserving Clustering." Proceedings of IEEE/KDD (to be added).

---

## 🏗️ System Architecture

RACE-FI is built as a modular full-stack application for real-time monitoring and scalable experiment management.

```mermaid
graph TD
    subgraph "Frontend Layer (React + Vite)"
        UI[Interactive Dashboard]
        Viz[Real-time Visualizations]
        UI --> Viz
    end

    subgraph "Service Layer (FastAPI)"
        API[Admin & Execution API]
        WS[WebSocket Manager]
        Task[Celery Task Queue]
        API --> WS
        API --> Task
    end

    subgraph "ML Core (firppc)"
        Clust[RPPC Algorithm]
        Metr[Impact Metrics]
        Proc[Data Pipelines]
        Clust --> Metr
        Proc --> Clust
    end

    subgraph "Infrastructure"
        DB[(PostgreSQL)]
        Cache[(Redis)]
        DOCK[(Docker)]
    end

    UI <--> API
    WS <--> Viz
    Task <--> Cache
    Task <--> DB
    API <--> DB
```

---

## ✨ Features

- **🚀 Real-time Clustering**: Fast, adaptive clustering designed for streaming transaction environments.
- **💰 Financial Impact Awareness**: Built-in weight logic to prioritize fraudulent transactions with higher monetary value.
- **📊 Interactive Metrics**: Live dashboard with ROC-AUC, Precision, Recall, and specific Financial Impact metrics.
- **🧪 Research Platform**: Configurable experiment runner to reproduce paper results across multiple datasets.
- **🔄 Robust Pipeline**: Automated scripts to download and preprocess industry-standard fraud datasets.
- **📑 Scientific Export**: One-click LaTeX table generation for papers and CSV export for raw result analysis.

---

## 🛠️ Technology Stack

- **ML Core**: `firppc` (NumPy, SciPy, Scikit-learn, Cython).
- **Backend**: Python 3.11, FastAPI, SQLAlchemy, Alembic, Celery, Redis.
- **Frontend**: React 18, Vite, Tailwind CSS, Recharts, Framer Motion.
- **Infra**: PostgreSQL, Docker Compose, Nginx (for production).

---

## 🚀 Installation & Local Setup

### 📋 Prerequisites

- **WSL2 / Linux** (Ubuntu 22.04+ recommended)
- **Docker & Docker Compose Desktop**
- **Kaggle API Credentials** (Required for dataset downloads)

### 🐋 Option 1: Docker (Single Command)

1. **Clone & Enter repo**:
   ```bash
   git clone <repo-url>
   cd RACE-FI
   ```

2. **Setup environment**:
   ```bash
   cp .env.example .env
   # Edit .env with your KAGGLE_USERNAME and KAGGLE_KEY
   ```

3. **Initialize and run**:
   ```bash
   docker compose -f docker/docker-compose.yml up --build
   ```

### 🐍 Option 2: Manual Local Setup (Developer)

1. **Run the automated setup script**:
   ```bash
   chmod +x setup.sh
   ./setup.sh
   # This installs Python deps, Node modules and initializes .env
   ```

2. **Start Infrastructure**:
   ```bash
   # Make sure PostgreSQL and Redis are running (or use docker for just these)
   docker run --name pg_racefi -e POSTGRES_PASSWORD=racefi -p 5432:5432 -d postgres
   docker run --name redis_racefi -p 6379:6379 -d redis
   ```

3. **Run Services (Separate terminals)**:
   - **Backend**: `cd backend && uvicorn main:app --reload`
   - **Frontend**: `cd frontend && npm run dev`
   - **Celery**: `celery -A backend.jobs worker --loglevel=info`

---

## 📊 Data Management

RACE-FI supports three major financial fraud datasets: `IEEE-CIS`, `IHR`, and `PaySim`.

### 1. Downloading
Ensure your `.env` has Kaggle credentials, then run:
```bash
python data_pipeline/download.py
```

### 2. Preprocessing
Use the targeted scripts to clean and transform datasets:
```bash
python data_pipeline/preprocess_ieee.py
python data_pipeline/preprocess_ihr.py
python data_pipeline/preprocess_paysim.py
```
Processed files will be stored in `data/processed/` as `.npz` files.

---

## 🧪 Experiments & Reproducibility

To recreate the benchmarks from the paper:

1. **Start all services** (API + DB).
2. **Execute the master runner**:
   ```bash
   python experiments/run_all.py --config experiments/configs/default_benchmark.yaml
   ```
3. **Monitor Progress**: Open the dashboard at `http://localhost:5173/experiments`.
4. **Export Findings**: Go to the **Export** tab to get the LaTeX performance tables.

---

## 📂 Project Structure

```text
RACE-FI/
├── backend/           # FastAPI, WebSockets, Celery Task Definitions
├── data/              # Storage for Raw and Preprocessed datasets (ignored)
├── data_pipeline/     # Dataset fetchers and cleaning logic
├── docker/            # Docker Compose manifests and build configs
├── experiments/       # Evaluation engine and JSON/YAML configs
├── firppc/            # Core FI-RPPC Machine Learning modules
├── frontend/          # React visualization dashboard
├── notebooks/         # Reference EDA and results analysis notebooks
├── tests/             # PyTest suite for ML core and API
├── setup.sh           # One-click environment prep
└── requirements.txt   # Core Python dependencies
```

---

## ⚖️ License

Distributed under the **MIT License**. See `LICENSE` for more information.

---

## 🤝 Contributing

Contributions are welcome! Please follow these steps:
1. Fork the Project.
2. Create your Feature Branch (`git checkout -b feature/AmazingFeature`).
3. Commit your Changes (`git commit -m 'Add some AmazingFeature'`).
4. Push to the Branch (`git push origin feature/AmazingFeature`).
5. Open a Pull Request.

---

> [!TIP]
> **Pro-tip**: For better performance during clustering on large datasets, ensure you have a modern CPU with AVX-2 support, as our core numerical logic is optimized for vectorized operations.
