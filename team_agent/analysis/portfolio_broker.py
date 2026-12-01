"""La cartera reconstruida con lo que realmente ejecutó el bróker.

QUÉ PREGUNTA CONTESTA
    No «esta cartera, ¿qué habría rendido con costes reales?» —eso sería
    conservar los pesos y cambiar los retornos— sino «si solo tuviéramos datos
    de bróker, ¿qué cartera saldría?». Son dos carteras distintas y la pantalla
    lo dice: distintos pesos, distinta resolución y distintos componentes.

POR QUÉ PARTES IGUALES Y NO HRP
    Con 22 estrategias hay 231 correlaciones que estimar y las curvas de MT5
    dan 201 retornos semanales: menos observaciones que parámetros. Un HRP
    sobre esa matriz repartiría siguiendo ruido y saldría en pantalla con la
    misma autoridad que el HRP del motor propio, que se calcula sobre barras
    horarias. Partes iguales no estima ninguna correlación, así que no puede
    inventar precisión.

POR QUÉ SE RELLENA HACIA DELANTE, Y SOLO DENTRO DEL TRAMO PROPIO
    Las curvas se muestrean cada ~8 días y cada estrategia se salta semanas
    distintas. Exigir que todas tengan muestra la misma semana dejaba 46
    semanas en común de las ~204 que tiene cada una. Rellenar es legítimo
    porque una curva de capital es un NIVEL: sin observación nueva, el nivel es
    el último conocido. Hacia atrás sería inventar un valor anterior a los
    datos que existen, y no se hace.

    Tiene un coste que se declara en pantalla: una semana rellenada produce un
    retorno cero que no ocurrió, y eso aplana algo la volatilidad.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from team_agent.analysis.mt5 import RUTA_RELATIVA
from team_agent.analysis.portfolio import portfolio_actual
from team_agent.persistence.db import connect

# Viernes: cierre de semana de mercado. Las curvas vienen a ~8 días, así que
# una rejilla semanal no pierde resolución real.
REJILLA = "W-FRI"

# `PERIODS_PER_YEAR` es para timeframes de backtest y no tiene clave semanal.
# Aquí la unidad es la semana de esta rejilla, no una barra del motor.
SEMANAS_POR_ANO = 52

# La cuarta columna de cada fila de `curva`: [fecha, python, etapa1, etapa2].
COL_BROKER = 3


@dataclass
class PortfolioBroker:
    """La cartera del bróker, a partes iguales entre lo que tiene curva."""

    equipo: str
    pesos: dict[str, float]
    nombres: dict[str, str]
    curva: list[dict] = field(default_factory=list)
    sharpe: float | None = None
    max_drawdown: float | None = None
    retorno_total: float | None = None
    n_estrategias: int = 0
    semanas: int = 0
    # Qué fracción de las semanas se rellenó por no haber muestra. Se declara
    # porque un retorno cero fabricado aplana la volatilidad.
    pct_rellenado: float = 0.0
    excluidas: dict[str, str] = field(default_factory=dict)


def _vacio(equipo: str, nombres: dict[str, str],
           excluidas: dict[str, str]) -> PortfolioBroker:
    return PortfolioBroker(equipo=equipo, pesos={}, nombres=nombres,
                           excluidas=excluidas)


def _fecha(s: str) -> date | None:
    """Convierte a fecha real antes de comparar, o `None` si no se puede.

    Las dos cadenas son ISO (`YYYY-MM-DD`) en la práctica, pero compararlas
    como texto es frágil: si MetaTrader exportara `YYYY.MM.DD`, el punto
    ordena por encima del guion en ASCII y toda fila pasaría el corte de fuera
    de muestra sin filtrar nada — el tramo de ajuste se colaría en la cartera
    sin más síntoma que un Sharpe mejor. Parsear a fecha real quita esa
    dependencia del formato exacto de la cadena.

    Un valor que no es NI guion NI punto —un dato de MT5 corrupto o con un
    formato que no se previó— no puede tumbar el endpoint: `/api/portfolio/broker`
    respondería 500 para todos los equipos por una fila de una sola estrategia.
    Devolver `None` en vez de propagar la excepción deja la decisión de qué
    hacer con esa fila en manos de quien llama, que la trata como si no
    pasara el corte (ver más abajo) — no como si lo pasara.
    """
    try:
        return date.fromisoformat(s.replace(".", "-"))
    except (ValueError, TypeError, AttributeError):
        return None


def _inicio_oos(base: Path, ids: list[str]) -> dict[str, str]:
    """Cuándo empieza el tramo fuera de muestra de cada una. No es común."""
    if not ids or not (base / "experiment.db").exists():
        return {}
    with connect(base / "experiment.db") as c:
        filas = c.execute(
            "SELECT strategy_id, period_start FROM backtest_results"
            " WHERE phase = 'outsample'").fetchall()
    return {f[0]: str(f[1])[:10] for f in filas if f[0] in set(ids) and f[1]}


def portfolio_broker(experiment_dir,
                     ruta_json: str | Path = RUTA_RELATIVA) -> PortfolioBroker:
    """Reparte a partes iguales entre las que tienen curva del bróker."""
    base = Path(experiment_dir)
    propio = portfolio_actual(base)
    nombres = propio.nombres
    ids = list(propio.pesos)
    if not ids:
        return _vacio(propio.equipo, nombres, {})

    ruta = Path(ruta_json)
    if not ruta.exists():
        return _vacio(propio.equipo, nombres, {})

    crudo = json.loads(ruta.read_text(encoding="utf-8"))
    desde = _inicio_oos(base, ids)
    excluidas: dict[str, str] = {}
    series: dict[str, pd.Series] = {}
    rellenos: list[float] = []

    for sid in ids:
        entrada = crudo.get(sid)
        if entrada is None:
            excluidas[sid] = "todavía no se ha verificado en MetaTrader"
            continue
        corte = desde.get(sid, "")
        corte_fecha = _fecha(corte) if corte else None
        if corte and corte_fecha is None:
            # El propio corte (period_start en la base) no se pudo leer: no
            # hay forma honesta de saber qué fila es fuera de muestra, así
            # que se excluye la estrategia entera en vez de arriesgarse a
            # colar el tramo de ajuste sin filtrar.
            excluidas[sid] = "la fecha de corte fuera de muestra no se pudo leer"
            continue

        filas: list[tuple[str, float]] = []
        for f in (entrada.get("curva") or []):
            if len(f) <= COL_BROKER or f[COL_BROKER] is None:
                continue
            if corte_fecha is not None:
                fecha_fila = _fecha(f[0])
                # Una fecha que no se puede leer no se asume fuera de
                # muestra solo porque no se pudo comparar: se trata como si
                # no pasara el corte, que es el lado seguro de este filtro.
                if fecha_fila is None or fecha_fila < corte_fecha:
                    continue
            filas.append((f[0], f[COL_BROKER]))
        if len(filas) < 2:
            excluidas[sid] = "no dejó curva del bróker en el tramo fuera de muestra"
            continue
        s = pd.Series([float(v) for _, v in filas],
                      index=pd.to_datetime([d for d, _ in filas]))
        semanal = s.resample(REJILLA).last()
        rellenos.append(float(semanal.isna().mean()))
        series[sid] = semanal.ffill()

    if len(series) < 2:
        for sid in series:
            excluidas[sid] = "no hay otra con curva con la que repartir"
        return _vacio(propio.equipo, nombres, excluidas)

    # `dropna` recorta al tramo que todas cubren. Como cada serie ya viene
    # rellenada DENTRO de su tramo, lo único que corta aquí son los bordes:
    # nadie recibe un valor anterior a su primera observación.
    marco = pd.DataFrame(series).dropna()
    if len(marco) < 3:
        return _vacio(propio.equipo, nombres, excluidas)

    retornos = marco.pct_change().dropna()
    # Partes iguales: la cartera es la media simple de los retornos semanales.
    cartera = retornos.mean(axis=1)
    curva = (1 + cartera).cumprod()
    # `pct_change` descarta la primera fecha de `marco` (no tiene fila anterior
    # con la que compararse). Se repone en 1.0: es el punto de partida antes de
    # cualquier retorno, no un valor inventado.
    curva = pd.concat([pd.Series([1.0], index=marco.index[:1]), curva])

    sd = float(cartera.std())
    # Una desviación degenerada no da un Sharpe de 0.0: da un Sharpe que no se
    # puede calcular. Confundir "no medido" con "cero" es el defecto que este
    # codebase trata como crítico en cualquier otra métrica de la cartera.
    sharpe = (float(cartera.mean() / sd * np.sqrt(SEMANAS_POR_ANO))
              if sd > 1e-12 else None)
    dd = float((curva / curva.cummax() - 1).min())
    peso = 1.0 / len(series)

    return PortfolioBroker(
        equipo=propio.equipo,
        pesos={sid: peso for sid in series},
        nombres=nombres,
        curva=[{"t": t.isoformat(), "v": float(v)} for t, v in curva.items()],
        sharpe=sharpe,
        max_drawdown=dd,
        retorno_total=float(curva.iloc[-1]) - 1.0,
        n_estrategias=len(series),
        semanas=len(curva),
        pct_rellenado=float(np.mean(rellenos)) if rellenos else 0.0,
        excluidas=excluidas)
