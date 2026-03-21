from __future__ import annotations

import datetime as dt

from sqlalchemy import Float, ForeignKey, Index, Integer, String
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class Experiment(Base):
    __tablename__ = "experiments"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(String(64), nullable=False)

    dataset: Mapped[str] = mapped_column(String(32), nullable=False)
    algorithm: Mapped[str] = mapped_column(String(64), nullable=False)

    alpha: Mapped[float] = mapped_column(Float, nullable=True)
    seed: Mapped[int] = mapped_column(Integer, nullable=False)
    k: Mapped[int] = mapped_column(Integer, nullable=False)

    nmi: Mapped[float] = mapped_column(Float, nullable=False)
    rpps: Mapped[float] = mapped_column(Float, nullable=False)
    ari: Mapped[float] = mapped_column(Float, nullable=False)
    silhouette: Mapped[float] = mapped_column(Float, nullable=False)

    runtime_seconds: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)

    created_at: Mapped[dt.datetime] = mapped_column(
        String(32),  # stored as ISO string for portability; FastAPI visualization only.
        nullable=False,
        default=lambda: dt.datetime.utcnow().isoformat(),
    )

    __table_args__ = (
        Index("idx_experiments_dataset_algorithm", "dataset", "algorithm"),
    )


class WeightSnapshot(Base):
    __tablename__ = "weight_snapshots"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    dataset: Mapped[str] = mapped_column(String(32), nullable=False)
    alpha: Mapped[float] = mapped_column(Float, nullable=False)

    point_index: Mapped[int] = mapped_column(Integer, nullable=False)
    ilds_norm: Mapped[float] = mapped_column(Float, nullable=False)
    drw_norm: Mapped[float] = mapped_column(Float, nullable=False)
    w_composite: Mapped[float] = mapped_column(Float, nullable=False)

    created_at: Mapped[dt.datetime] = mapped_column(
        String(32),
        nullable=False,
        default=lambda: dt.datetime.utcnow().isoformat(),
    )

