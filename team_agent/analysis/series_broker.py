"""Serie horaria de una estrategia tal como la ejecutó el bróker (etapa 2 de MT5).

Misma grilla que `series_catalogo` (horario bróker desde 2018-01-01, tramo fuera
de muestra) para que los motores del navegador —Portfolio y Challenge— puedan
cambiar de fuente sin cambiar de código. Diseño en la web:
`docs/superpowers/specs/2026-09-16-fuente-broker-design.md`.

DE DÓNDE SALE EL DATO
    Del CSV `<id>_e2.csv` que cada EA escribe en `Common/Files` del terminal:
    una fila por pata con hora de entrada y salida, precio, tamaño, beneficio,
    swap y comisión. Las estrategias de pares traen dos patas por operación,
    con su `simbolo`.

CÓMO SE RECONSTRUYE LA CURVA HORA A HORA
    El CSV solo conoce el resultado realizado al cierre; para ver lo que pasó
    dentro de cada operación se marca a mercado con las barras de 5 minutos
    del bróker (`data/broker/<simbolo>.parquet`). El valor por punto se deriva
    de la propia operación —`beneficio / ((salida − entrada) × signo)`—, así
    no depende del tamaño de contrato ni de la divisa de cotización, y la
    pata termina exactamente en su beneficio. Es la reconstrucción que el
    usuario validó en `challenge_guardian.ipynb` (diferencia < 1 USD).

QUÉ SE DIVIDE POR QUÉ
    El retorno de cada hora es la variación del flotante de todas las patas,
    más la comisión en la hora de salida, dividido por el depósito de la
    etapa 2 (elegido para que los lotes reproduzcan el nominal de Python). El
    swap va en un bloque aparte: el tester aplica la tarifa de hoy a toda la
    historia (decisions/0120), así que se ofrece como cota, no como medición.
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from team_agent.analysis.series_catalogo import ORIGEN

COLUMNAS = ("direccion", "barra_ejecucion_entrada", "precio_entrada", "barra_ejecucion_salida",
            "precio_salida", "beneficio", "swap", "comision")


def cierres_horarios(barras: pd.DataFrame) -> pd.Series:
    """Cierre de la última barra de 5 minutos de cada hora, arrastrado en las horas sin barras."""
    if not isinstance(barras.index, pd.DatetimeIndex):
        raise ValueError("Las barras necesitan un índice de fechas")
    cierre = barras["close"].sort_index().resample("1h").last().ffill()
    return cierre[np.isfinite(cierre)]


def serie_broker(operaciones: pd.DataFrame, cierres: Callable[[str], pd.Series], deposito: float,
                 inicio: str, fin: str, simbolo_defecto: str, marcar_a_mercado: bool = True) -> dict:
    """Retornos por hora de la estrategia en [inicio, fin], en fracción del depósito.

    `operaciones`: filas del CSV del arnés; si trae `simbolo`, cada fila es una pata.
    `cierres(simbolo)`: cierres horarios del símbolo (ver `cierres_horarios`).
    Con `marcar_a_mercado=False` sale la curva de balance (todo el beneficio en la hora de
    salida), que es la contabilidad de la referencia de MT5 y sirve para validar.
    """
    if not (deposito > 0) or not np.isfinite(deposito):
        raise ValueError("El depósito debe ser positivo")
    for c in COLUMNAS:
        if c not in operaciones.columns:
            raise ValueError(f"Falta la columna {c}")
    desde_ts = pd.Timestamp(inicio).floor("h")
    hasta_ts = pd.Timestamp(fin).floor("D") + pd.Timedelta(days=1)
    if hasta_ts <= desde_ts:
        raise ValueError("El tramo está vacío")
    horas = pd.date_range(desde_ts, hasta_ts, freq="1h", inclusive="left")
    r = np.zeros(len(horas))
    swap = np.zeros(len(horas))
    cache: dict[str, pd.Series] = {}

    def cierre_de(simbolo: str) -> pd.Series:
        if simbolo not in cache:
            cache[simbolo] = cierres(simbolo)
        return cache[simbolo]

    def indice_hora(ts: pd.Timestamp) -> int:
        return int((ts.floor("h") - desde_ts) / pd.Timedelta(hours=1))

    for fila in operaciones.itertuples(index=False):
        if pd.isna(fila.barra_ejecucion_salida) or pd.isna(fila.precio_salida):
            continue  # abierta al final del tester: no hay resultado que repartir
        simbolo = str(getattr(fila, "simbolo", simbolo_defecto) or simbolo_defecto).lower()
        entrada, salida = pd.Timestamp(fila.barra_ejecucion_entrada), pd.Timestamp(fila.barra_ejecucion_salida)
        if salida < entrada:
            raise ValueError("Una operación sale antes de entrar")
        signo = 1.0 if str(fila.direccion).lower() in ("largo", "long", "buy") else -1.0
        beneficio, comision, sw = float(fila.beneficio), float(fila.comision), float(fila.swap)
        movimiento = (float(fila.precio_salida) - float(fila.precio_entrada)) * signo
        valor_punto = beneficio / movimiento if movimiento != 0 else 0.0
        h_in, h_out = indice_hora(entrada), indice_hora(salida)
        # Flotante al cierre de cada hora entre la entrada y la salida, anclado al beneficio en la salida.
        flotante: dict[int, float] = {}
        if marcar_a_mercado and h_out > h_in and valor_punto != 0.0:
            serie = cierre_de(simbolo)
            tramo = serie[(serie.index >= entrada.floor("h")) & (serie.index < salida.floor("h"))]
            for ts, cierre in tramo.items():
                flotante[indice_hora(ts)] = (float(cierre) - float(fila.precio_entrada)) * signo * valor_punto
        flotante[h_out] = beneficio
        anterior = 0.0
        for h in sorted(flotante):
            valor = flotante[h]
            if 0 <= h < len(r):
                r[h] += valor - anterior
            anterior = valor
        if 0 <= h_out < len(r):
            r[h_out] += comision
            swap[h_out] += sw
    r /= deposito
    swap /= deposito
    if not (np.isfinite(r).all() and np.isfinite(swap).all()):
        raise ValueError("La reconstrucción excede el rango numérico")
    desde = int((desde_ts - ORIGEN) / pd.Timedelta(hours=1))
    if desde < 0:
        raise ValueError("La serie empieza antes del origen 2018-01-01")
    return {
        "paso": "1h", "origen": ORIGEN.isoformat(), "zona": "broker", "fuente": "broker" if marcar_a_mercado else "broker-balance",
        "outsample": {"desde": desde, "r": np.round(r, 8).tolist()},
        "swap": {"r": np.round(swap, 8).tolist()},
    }
