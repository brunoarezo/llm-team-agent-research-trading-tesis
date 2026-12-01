"""Dónde queda el corte IS/OOS de cada instrumento, la primera vez que se calcula, para siempre.

POR QUÉ EXISTE (riesgo R1, ESTADO.md)
    `split_is_oos` corta en `int(len(datos) * IS_FRACTION)`: una fracción del NÚMERO DE BARRAS, no una
    fecha. El ciclo semanal (`decisions/0136`) anexa barras a `data/broker/` cada semana, así que dos
    ideas del mismo instrumento minadas en semanas distintas — con idéntica configuración — caerían en
    cortes distintos. "Mismo config_sha" dejaría de implicar "mismo experimento".

QUÉ HACE
    La primera vez que `SplitProvider` parte un `(símbolo, timeframe, fuente)`, graba hasta qué barra
    llegaban los datos en ese momento (`hasta`). Las corridas siguientes, aunque el parquet haya
    crecido, recortan los datos a esa misma barra antes de partir: la aritmética es la misma, sobre el
    mismo prefijo, así que el resultado es exactamente el mismo Split, byte a byte.

    Es del instrumento, no de la estrategia: todas las ideas de un mismo `(símbolo, timeframe)` ya
    comparten split dentro de una corrida (el caché en memoria de `SplitProvider` lo garantiza); esto
    extiende esa misma garantía entre corridas.

QUÉ NO HACE
    No re-parte nada ya aprobado: las 252 aprobadas actuales tienen su tramo fuera de muestra congelado
    en su propio parquet (`decisions/0128`), ajeno a este archivo. Este archivo solo evita que una idea
    NUEVA, minada después de que los datos crecieron, caiga en un corte distinto al de una idea del
    mismo instrumento minada antes.

CÓMO ABRIR UNA COHORTE NUEVA
    Borrar (o mover) este archivo es la decisión explícita de re-partir todo el universo con los datos
    de hoy. Se documenta como decisión, no se hace por accidente.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

RUTA_POR_DEFECTO = Path(__file__).resolve().parent / "splits_congelados.json"


def _clave(symbol: str, timeframe: str, source: str) -> str:
    return f"{symbol}_{timeframe}@{source}"


def cargar(ruta: Path = RUTA_POR_DEFECTO) -> dict:
    if not ruta.exists():
        return {}
    return json.loads(ruta.read_text("utf-8"))


def hasta_congelado(symbol: str, timeframe: str, source: str, ruta: Path = RUTA_POR_DEFECTO) -> pd.Timestamp | None:
    """La última barra que se usó la vez que se partió este instrumento, si ya se partió alguna vez."""
    entrada = cargar(ruta).get(_clave(symbol, timeframe, source))
    return pd.Timestamp(entrada["hasta"]) if entrada else None


def congelar(symbol: str, timeframe: str, source: str, split, ruta: Path = RUTA_POR_DEFECTO) -> None:
    """Graba el split, solo la primera vez: si la clave ya existe, no la toca.

    Las cuatro fechas (es_desde/es_hasta/oos_desde/oos_hasta) son para auditar a simple vista; lo único
    que `hasta_congelado` necesita para reproducir el split es `hasta`."""
    datos = cargar(ruta)
    clave = _clave(symbol, timeframe, source)
    if clave in datos:
        return
    datos[clave] = {
        "es_desde": split.in_sample.index[0].isoformat(),
        "es_hasta": split.in_sample.index[-1].isoformat(),
        "oos_desde": split.out_of_sample.index[0].isoformat(),
        "oos_hasta": split.out_of_sample.index[-1].isoformat(),
        "hasta": split.out_of_sample.index[-1].isoformat(),
    }
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(json.dumps(datos, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
