"""Congelado y trazabilidad de la configuración del experimento.

Fuente: decisions/0006.

POR QUÉ EXISTE
    El repo preview relajó sus umbrales a mitad de experimento para subir
    throughput, y lo dejó documentado en un comentario. Para una fábrica
    comercial es una decisión razonable; para una tesis significa que los
    resultados anteriores y posteriores a esa fecha vienen de experimentos
    distintos y **desde los outputs no hay forma de distinguir cuál es cuál**.

    La defensa no es la disciplina —ellos la tenían— sino que la relajación se
    vuelva visible en los datos: cada fila de resultados lleva estampado el
    hash de la configuración con la que se produjo. Un revisor corre
    `SELECT DISTINCT config_sha FROM backtest_results` y ve de inmediato si el
    experimento fue homogéneo.

QUÉ ENTRA EN EL HASH
    Todo lo que puede cambiar qué estrategias se aprueban: umbrales de gates,
    pisos de operaciones, costes, período y split. No entran rutas de archivos
    ni parámetros de rendimiento, que no afectan a los resultados.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from team_agent.config import costs, gates, settings, teams, universe


def decision_relevant_config() -> dict[str, Any]:
    """Instantánea de todo lo que puede alterar qué estrategias se aprueban."""
    return {
        # Distingue los dos brazos del laboratorio en un único vistazo
        # (decisions/0141): ver settings.LAB_VERSION.
        "lab_version": settings.LAB_VERSION,
        # Cambiar de fuente cambia precios, volumen y numero de barras, asi que
        # cambia que estrategias se aprueban (decisions/0037).
        "data_source": settings.DATA_SOURCE,
        "period": {
            "start": universe.EXPERIMENT_START,
            "is_fraction": universe.IS_FRACTION,
            # La particion decide sobre que datos se aprueba (decisions/0049).
            "tres_tramos": settings.TRES_TRAMOS,
            "min_trades_por_tramo": dict(gates.MIN_TRADES_POR_TRAMO),
        },
        "universe": {
            i.symbol: {"asset_class": i.asset_class, "start": i.start, "cohort": i.cohort}
            for i in universe.UNIVERSE
        },
        "gates": {
            "all": [g.value for g in gates.ALL_GATES],
            "min_trades": dict(gates.MIN_TRADES),
            "high_timeframes": list(gates.HIGH_TIMEFRAMES),
            "cost_stress_min_sharpe": gates.COST_STRESS_MIN_SHARPE,
            # Veta antes del tramo de evaluación, así que cambia qué se
            # aprueba y qué ni llega a juzgarse (decisions/0143).
            "cost_stress_ajuste": {
                "veta": True, "min_sharpe": gates.COST_STRESS_MIN_SHARPE},
            # Cuántas sub-ventanas mide el gate 4. No veta, pero cambia lo que
            # dice el informe de cada estrategia (decisions/0147).
            "wf_ventanas_ajuste": gates.WF_VENTANAS_AJUSTE,
            "min_plateau_width": gates.MIN_PLATEAU_WIDTH,
            "plateau_floor": gates.PLATEAU_FLOOR,
            "min_deflated_sharpe": gates.MIN_DEFLATED_SHARPE,
            "stop_atr_max": settings.STOP_ATR_MAX,
        },
        "backtest": settings.BACKTEST_CONFIG,
        "optimizer": settings.OPTIMIZER_CONFIG,
        "auto_veto": settings.AUTO_VETO,
        # El brazo de debate cambia si un STRONG_REJECT veta de plano o tiene
        # que sobrevivir a su propia prueba, así que cambia qué se aprueba
        # (decisions/0095).
        "debate_mode": settings.DEBATE_MODE,
        # El brazo de stop cambia qué estrategias se aprueban -- un stop corta
        # ganadoras además de perdedoras-- así que tiene que dejar rastro
        # (decisions/0117).
        "stop_mode": settings.STOP_MODE,
        "overfitting_gap_threshold": settings.OVERFITTING_GAP_THRESHOLD,
        "costs": {
            symbol: {
                "spread_bps": c.spread_bps,
                "commission_bps": c.commission_bps,
            }
            for symbol, c in sorted(costs.COSTS.items())
        },
        "cost_stress_multipliers": list(costs.COST_STRESS_MULTIPLIERS),
        # Qué modelo ocupa cada rol en cada equipo. Es lo que MÁS determina qué
        # estrategias se aprueban —es el tratamiento del experimento— y faltaba.
        # Sin esto, cambiar la gama de un rol a mitad de corrida no dejaría
        # rastro en los datos, que es justo lo que el hash existe para evitar.
        "team_models": {
            equipo: dict(sorted(roles.items()))
            for equipo, roles in sorted(teams.TEAM_MODEL_ASSIGNMENTS.items())
        },
    }


def config_sha() -> str:
    """Hash estable de la configuración decisiva.

    `sort_keys` garantiza que reordenar un diccionario en el código fuente no
    cambie el hash; solo lo cambia un valor distinto.
    """
    payload = json.dumps(decision_relevant_config(), sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
