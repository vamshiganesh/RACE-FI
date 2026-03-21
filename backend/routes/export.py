from __future__ import annotations

from fastapi import APIRouter
from pydantic import BaseModel
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

import numpy as np

from backend.config import settings
from backend.db.models import Experiment


router = APIRouter()


class ExportLatexRequest(BaseModel):
    dataset: str


def _get_session() -> Session:
    engine = create_engine(settings.database_url, future=True)
    return Session(engine)


@router.post("/export-latex")
def export_latex(req: ExportLatexRequest) -> dict[str, str]:
    with _get_session() as session:
        stmt = select(Experiment).where(Experiment.dataset == req.dataset)
        rows = session.execute(stmt).scalars().all()

    if not rows:
        return {"latex": f"% No results found for dataset={req.dataset}\n"}

    # Build a simple LaTeX table of means/stds for key metrics.
    algorithms = sorted({r.algorithm for r in rows})

    def summarize(algo: str, metric: str):
        vals = np.array([getattr(r, metric) for r in rows if r.algorithm == algo], dtype=float)
        return float(np.mean(vals)), float(np.std(vals))

    header = "\\begin{tabular}{lrrrr}\n\\hline\nAlgorithm & NMI & RPPS & ARI & Silhouette \\\\\n\\hline\n"
    lines = []
    for algo in algorithms:
        nmi_m, nmi_s = summarize(algo, "nmi")
        rpps_m, rpps_s = summarize(algo, "rpps")
        ari_m, ari_s = summarize(algo, "ari")
        sil_m, sil_s = summarize(algo, "silhouette")
        # Match typical paper formatting: mean ± std with 3 decimals.
        lines.append(
            f"{algo} & {nmi_m:.3f} $\\pm$ {nmi_s:.3f} & {rpps_m:.3f} $\\pm$ {rpps_s:.3f} & {ari_m:.3f} $\\pm$ {ari_s:.3f} & {sil_m:.3f} $\\pm$ {sil_s:.3f} \\\\"
        )
    footer = "\\hline\n\\end{tabular}\n"

    latex = header + "\n".join(lines) + "\n" + footer
    return {"latex": latex}

