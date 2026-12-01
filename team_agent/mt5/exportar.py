"""Los CSV que consumen los notebooks.

Fuente: decisions/0059.

FORMATO LARGO Y NO UNA TABLA POR MOTOR
    Una fila por operación, con `motor`, `etapa` y `tramo` diciendo de dónde
    viene. El notebook compara con un `groupby` en vez de reestructurar nada, y
    añadir una etapa nueva no cambia el esquema.

LA PROCEDENCIA ES OBLIGATORIA EN LAS MÉTRICAS
    Dos corridas contra brókers distintos no son comparables y nada lo
    delataría. Es el mismo razonamiento por el que `sessions` guarda
    `data_source` (decisions/0037), así que aquí se exige en vez de permitir que
    quede vacía.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from team_agent.mt5.conciliar import Conciliacion, Operacion
from team_agent.mt5.metricas import CAPITAL_INICIAL, calcular, pnl
from team_agent.mt5.seleccion import Aprobada

MOTORES = ("python", "mt5")
ETAPAS = ("mismos_datos", "broker_real")
TRAMOS = ("insample", "outsample")

COLUMNAS_TRADES = (
    "strategy_id", "nombre", "symbol", "timeframe",
    "motor", "etapa", "tramo", "n", "direccion",
    "barra_senal_entrada", "barra_ejecucion_entrada", "precio_entrada",
    "barra_senal_salida", "barra_ejecucion_salida", "precio_salida",
    "tamano", "pnl_bruto", "coste", "pnl_neto", "retorno", "equity_tras",
    "emparejada_con", "motivo_no_emparejada",
)

COLUMNAS_METRICAS = (
    "strategy_id", "nombre", "symbol", "timeframe", "motor", "etapa", "tramo",
    "n_trades", "sharpe_ratio", "sortino_ratio", "calmar_ratio", "max_drawdown",
    "total_return", "win_rate", "profit_factor", "expectancy",
    "terminal", "broker", "servidor", "fecha_corrida",
    "n_iteraciones", "pct_emparejadas",
)

PROCEDENCIA_OBLIGATORIA = ("terminal", "broker", "servidor", "fecha_corrida")


@dataclass(frozen=True)
class Corrida:
    estrategia: Aprobada
    motor: str
    etapa: str
    tramo: str
    operaciones: list[Operacion]
    ohlcv: pd.DataFrame
    fees: float

    @property
    def clave(self) -> tuple[str, str, str]:
        return (self.estrategia.id, self.etapa, self.tramo)

    def validar(self) -> None:
        for campo, permitidos in (
            ("motor", MOTORES), ("etapa", ETAPAS), ("tramo", TRAMOS),
        ):
            valor = getattr(self, campo)
            if valor not in permitidos:
                raise ValueError(
                    f"{campo} {valor!r} no está declarado: usar {permitidos}"
                )


def tabla_trades(
    corridas: list[Corrida],
    conciliaciones: dict[tuple[str, str, str], Conciliacion] | None = None,
) -> pd.DataFrame:
    """Formato largo, una fila por operación."""
    conciliaciones = conciliaciones or {}
    filas: list[dict] = []

    for corrida in corridas:
        corrida.validar()
        pares, motivos = _indice_de_emparejamiento(
            conciliaciones.get(corrida.clave), corrida.motor
        )
        equity = CAPITAL_INICIAL

        for op in sorted(corrida.operaciones, key=lambda o: o.barra_senal_entrada):
            neto = pnl(op, corrida.fees)
            bruto = _bruto(op)
            base = equity
            equity += neto if neto == neto else 0.0  # NaN = operación abierta

            filas.append(
                {
                    "strategy_id": corrida.estrategia.id,
                    "nombre": corrida.estrategia.nombre,
                    "symbol": corrida.estrategia.symbol,
                    "timeframe": corrida.estrategia.timeframe,
                    "motor": corrida.motor,
                    "etapa": corrida.etapa,
                    "tramo": corrida.tramo,
                    "n": op.n,
                    "direccion": op.direccion,
                    "barra_senal_entrada": op.barra_senal_entrada,
                    "barra_ejecucion_entrada": op.barra_ejecucion_entrada,
                    "precio_entrada": op.precio_entrada,
                    "barra_senal_salida": op.barra_senal_salida,
                    "barra_ejecucion_salida": op.barra_ejecucion_salida,
                    "precio_salida": op.precio_salida,
                    "tamano": op.tamano,
                    "pnl_bruto": bruto,
                    "coste": bruto - neto if neto == neto else float("nan"),
                    "pnl_neto": neto,
                    "retorno": neto / base if base else float("nan"),
                    "equity_tras": equity,
                    "emparejada_con": pares.get(op.clave),
                    "motivo_no_emparejada": motivos.get(op.clave),
                }
            )

    return pd.DataFrame(filas, columns=list(COLUMNAS_TRADES))


def _bruto(op: Operacion) -> float:
    if op.precio_salida is None:
        return float("nan")
    return (op.precio_salida - op.precio_entrada) * op.tamano


def _indice_de_emparejamiento(
    conciliacion: Conciliacion | None, motor: str
) -> tuple[dict, dict]:
    """Con quién empareja cada operación, y por qué no lo hace si no empareja."""
    if conciliacion is None:
        return {}, {}

    pares: dict = {}
    for op_py, op_mt5 in conciliacion.emparejadas:
        propia, otra = (op_py, op_mt5) if motor == "python" else (op_mt5, op_py)
        pares[propia.clave] = otra.n

    huerfanas = (
        conciliacion.huerfanas_python if motor == "python" else conciliacion.huerfanas_mt5
    )
    lado = "MT5" if motor == "python" else "el motor de Python"
    motivos = {
        op.clave: f"sin contraparte en {lado} para la barra de señal {op.barra_senal_entrada}"
        for op in huerfanas
    }
    return pares, motivos


def tabla_metricas(corridas: list[Corrida], procedencia: dict) -> pd.DataFrame:
    """Una fila por corrida, con las nueve métricas y de dónde salieron."""
    faltan = [c for c in PROCEDENCIA_OBLIGATORIA if not procedencia.get(c)]
    if faltan:
        raise ValueError(
            "la procedencia es obligatoria y falta " + ", ".join(faltan) + ": dos "
            "corridas contra brókers distintos no son comparables y sin este "
            "dato nada lo delataría"
        )

    filas = []
    for corrida in corridas:
        corrida.validar()
        m = calcular(
            corrida.operaciones, corrida.ohlcv, corrida.estrategia.timeframe, corrida.fees
        )
        filas.append(
            {
                "strategy_id": corrida.estrategia.id,
                "nombre": corrida.estrategia.nombre,
                "symbol": corrida.estrategia.symbol,
                "timeframe": corrida.estrategia.timeframe,
                "motor": corrida.motor,
                "etapa": corrida.etapa,
                "tramo": corrida.tramo,
                "n_trades": m.n_trades,
                "sharpe_ratio": m.sharpe_ratio,
                "sortino_ratio": m.sortino_ratio,
                "calmar_ratio": m.calmar_ratio,
                "max_drawdown": m.max_drawdown,
                "total_return": m.total_return,
                "win_rate": m.win_rate,
                "profit_factor": m.profit_factor,
                "expectancy": m.expectancy,
                **{c: procedencia.get(c) for c in PROCEDENCIA_OBLIGATORIA},
                "n_iteraciones": procedencia.get("n_iteraciones"),
                "pct_emparejadas": procedencia.get("pct_emparejadas"),
            }
        )
    return pd.DataFrame(filas, columns=list(COLUMNAS_METRICAS))


def escribir(tabla: pd.DataFrame, destino: Path) -> Path:
    destino = Path(destino)
    destino.parent.mkdir(parents=True, exist_ok=True)
    tabla.to_csv(destino, index=False, encoding="utf-8", lineterminator="\n")
    return destino
