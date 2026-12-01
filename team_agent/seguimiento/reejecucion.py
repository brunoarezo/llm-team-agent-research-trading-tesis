"""Re-ejecutar una aprobada con sus parámetros congelados sobre la serie más larga.

MISMO CÓDIGO, MISMOS PARÁMETROS, SERIE MÁS LARGA
    Los retornos de las barras viejas tienen que salir idénticos y al final
    aparecer los nuevos. No se re-optimiza: una re-optimización cambia el
    prefijo y es otra estrategia. Tampoco se vuelve a partir la serie: el
    corte del tramo fuera de muestra es una fracción de las barras cargadas
    (`split_is_oos`), así que con más barras se movería solo. Acá el tramo
    empieza **exactamente** en la primera barra de los retornos que se
    guardaron al aprobarla, y termina en el corte del último día con datos
    después (`semana.corte_publicable`).

QUÉ SE COMPRUEBA ANTES DE ESCRIBIR
    Los retornos nuevos, sobre el índice de los originales, se comparan valor
    a valor. Cuatro veredictos:

    identica          prefijo igual barra a barra           -> se guarda
    solo_ultima_barra difiere solo la última barra original -> se guarda y se avisa
    distinta          difiere antes                          -> NO se guarda
    mas_corta         faltan barras del original             -> NO se guarda

    `solo_ultima_barra` existe porque el parquet original terminó a mitad de
    barra (2026-04-27 21:35 en una barra de 2h que cierra a las 22:00): al
    completarse cambia su cierre, y con él el retorno de esa barra si había
    posición abierta. Es esperable la primera vez y sospechoso después.
    `distinta` es la señal de que algo del motor cambió resultados viejos.

DÓNDE QUEDA
    `<experimento>/seguimiento/<id>/outsample_returns.parquet`, con un
    `estado.json` al lado. `exportar_estatico` prefiere esa serie a la de
    `backtests/` cuando existe; así el export del catálogo sigue siendo uno
    solo y los ids no cambian.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from team_agent.agents.code_contract import compile_strategy
from team_agent.backtesting.engine import run_backtest, run_pair_backtest
from team_agent.config.settings import DATA_SOURCE
from team_agent.persistence.db import connect

CARPETA = "seguimiento"
TOLERANCIA = 1e-12


@dataclass
class Aprobada:
    id: str
    simbolo: str
    timeframe: str
    params: dict
    codigo: str
    fuente: str
    base: Path
    stop_atr: float | None
    retornos_originales: pd.Series

    @property
    def es_par(self) -> bool:
        return "-" in self.simbolo

    @property
    def simbolos(self) -> tuple[str, ...]:
        return tuple(self.simbolo.split("-"))

    @property
    def inicio(self) -> pd.Timestamp:
        return self.retornos_originales.index[0]


@dataclass
class Reejecucion:
    id: str
    veredicto: str
    retornos: pd.Series | None
    corte: pd.Timestamp
    barras_originales: int
    barras_nuevas: int
    primera_diferencia: pd.Timestamp | None
    max_diferencia: float

    @property
    def se_guarda(self) -> bool:
        return self.veredicto in ("identica", "solo_ultima_barra")

    @property
    def ultima_barra(self) -> pd.Timestamp | None:
        return self.retornos.index[-1] if self.retornos is not None and len(self.retornos) else None

    def resumen(self) -> str:
        if self.veredicto == "identica":
            return f"identica, +{self.barras_nuevas} barras hasta {self.ultima_barra}"
        if self.veredicto == "solo_ultima_barra":
            return (f"solo difiere la última barra original ({self.primera_diferencia}, "
                    f"{self.max_diferencia:.2e}); +{self.barras_nuevas} barras")
        if self.veredicto == "distinta":
            return (f"DISTINTA desde {self.primera_diferencia} (máx {self.max_diferencia:.2e}): "
                    f"algo cambió resultados viejos; no se guarda")
        return f"{self.veredicto.upper()}: no se guarda"


def aprobadas_de(experimento: Path) -> list[Aprobada]:
    """Las ACTIVE de un directorio de experimento, con su fuente de datos y su serie original."""
    base = Path(experimento)
    salida = []
    with connect(base / "experiment.db") as c:
        filas = c.execute(
            """SELECT s.id, s.symbol, s.timeframe, s.best_params, s.code_file,
                      COALESCE(se.data_source, ?) AS fuente, b.returns_file
               FROM strategies s
               JOIN backtest_results b ON b.strategy_id = s.id AND b.phase = 'outsample'
               LEFT JOIN sessions se ON se.team = s.team AND se.session_num = s.session_num
               WHERE s.status = 'ACTIVE' ORDER BY s.id""", (DATA_SOURCE,)).fetchall()
    for f in filas:
        if not f["returns_file"] or not f["best_params"]:
            raise ValueError(f"{f['id']}: aprobada sin serie fuera de muestra o sin parámetros")
        codigo = (base / f["code_file"].replace("\\", "/")).read_text("utf-8")
        retornos = pd.read_parquet(base / f["returns_file"].replace("\\", "/"))["return"]
        stop = base / "backtests" / f["id"] / "stop.json"
        stop_atr = json.loads(stop.read_text("utf-8"))["stop_atr"] if stop.exists() else None
        salida.append(Aprobada(
            id=f["id"], simbolo=f["symbol"], timeframe=f["timeframe"],
            params=json.loads(f["best_params"]), codigo=codigo, fuente=f["fuente"],
            base=base, stop_atr=stop_atr, retornos_originales=retornos))
    return salida


def _tramo(df: pd.DataFrame, inicio: pd.Timestamp, corte: pd.Timestamp) -> pd.DataFrame:
    return df[(df.index >= inicio) & (df.index < corte)]


def reejecutar(a: Aprobada, corte: pd.Timestamp, cargar: Callable[..., pd.DataFrame]) -> Reejecucion:
    """`cargar(symbol, timeframe, source=...)` devuelve el OHLCV ya remuestreado
    (la firma de `market_data.load`)."""
    modulo = compile_strategy(a.codigo, es_par=a.es_par)
    if a.es_par:
        sa, sb = a.simbolos
        da = _tramo(cargar(sa, a.timeframe, source=a.fuente), a.inicio, corte)
        db = _tramo(cargar(sb, a.timeframe, source=a.fuente), a.inicio, corte)
        comun = da.index.intersection(db.index)
        da, db = da.loc[comun], db.loc[comun]
        senales = modulo.generate_signals(da, db, **a.params)
        bt = run_pair_backtest(da, db, *senales, sa, sb, a.timeframe)
    else:
        df = _tramo(cargar(a.simbolo, a.timeframe, source=a.fuente), a.inicio, corte)
        ent, sal = modulo.generate_signals(df, **a.params)
        bt = run_backtest(df, ent, sal, a.simbolo, a.timeframe, stop_atr=a.stop_atr)
    nuevos = bt.portfolio.returns()
    nuevos.name = "return"
    return _juzgar(a, nuevos, corte)


def _juzgar(a: Aprobada, nuevos: pd.Series, corte: pd.Timestamp) -> Reejecucion:
    orig = a.retornos_originales
    n_orig = len(orig)
    comun = orig.index.intersection(nuevos.index)
    if len(comun) < n_orig:
        return Reejecucion(a.id, "mas_corta", None, corte, n_orig, 0, None, float("nan"))
    dif = np.abs(nuevos.loc[orig.index].to_numpy() - orig.to_numpy())
    distintas = np.flatnonzero(dif > TOLERANCIA)
    barras_nuevas = int((nuevos.index > orig.index[-1]).sum())
    if len(distintas) == 0:
        veredicto, primera = "identica", None
    elif distintas.tolist() == [n_orig - 1]:
        veredicto, primera = "solo_ultima_barra", orig.index[-1]
    else:
        veredicto, primera = "distinta", orig.index[distintas[0]]
    return Reejecucion(a.id, veredicto, nuevos if veredicto != "distinta" else None, corte,
                       n_orig, barras_nuevas, primera, float(dif.max()) if len(dif) else 0.0)


def ruta_serie(base: Path, id_: str) -> Path:
    return Path(base) / CARPETA / id_ / "outsample_returns.parquet"


def guardar(a: Aprobada, r: Reejecucion) -> Path:
    if not r.se_guarda:
        raise ValueError(f"{a.id}: veredicto {r.veredicto!r}, no se guarda")
    destino = ruta_serie(a.base, a.id)
    destino.parent.mkdir(parents=True, exist_ok=True)
    r.retornos.to_frame("return").to_parquet(destino)
    estado = {
        "id": a.id, "veredicto": r.veredicto, "corte": r.corte.isoformat(),
        "inicio": a.inicio.isoformat(), "ultima_barra": r.ultima_barra.isoformat(),
        "barras_originales": r.barras_originales, "barras": int(len(r.retornos)),
        "params": a.params, "stop_atr": a.stop_atr, "fuente": a.fuente,
        "primera_diferencia": r.primera_diferencia.isoformat() if r.primera_diferencia is not None else None,
        "max_diferencia": r.max_diferencia,
        "corrido_el": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (destino.parent / "estado.json").write_text(
        json.dumps(estado, ensure_ascii=False, indent=1), encoding="utf-8")
    return destino


def serie_vigente(base: Path, id_: str, returns_file: str) -> pd.Series:
    """La serie de seguimiento si existe; si no, la del backtest de aprobación."""
    seguimiento = ruta_serie(base, id_)
    origen = seguimiento if seguimiento.exists() else Path(base) / returns_file.replace("\\", "/")
    return pd.read_parquet(origen)["return"]


def serie_original(base: Path, returns_file: str) -> pd.Series:
    """La serie con la que se aprobó la estrategia, sin lo que el seguimiento sumó después."""
    return pd.read_parquet(Path(base) / returns_file.replace("\\", "/"))["return"]
