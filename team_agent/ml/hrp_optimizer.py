"""ML #3 — Hierarchical Risk Parity, vía PyPortfolioOpt. Usado por el Portfolio Creator
sobre TODO el Strategy Universe (activas + dormantes).

Fuente: roadmap_tesis.md, sección 4 (ML #3). Implementación: Mes 7 del roadmap.
"""

import pandas as pd


def compute_hrp_weights(returns_matrix: pd.DataFrame) -> dict[str, float]:
    raise NotImplementedError
