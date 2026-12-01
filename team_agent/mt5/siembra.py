"""Siembra del símbolo personalizado: parquet del repo → barras que lee MT5.

Fuente: decisions/0059.

POR QUÉ M1 SINTÉTICAS Y NO LAS BARRAS DIRECTAS
    Un símbolo personalizado guarda su historia en minutos y MT5 construye los
    timeframes altos agregando: apertura la primera, cierre la última, y los
    extremos por máximo y mínimo.

    Así que cada barra del repo se emite como cuatro M1 dispuestas para que esa
    agregación devuelva exactamente la barra original. `test_siembra.py` lo
    comprueba haciendo con pandas lo mismo que hará MT5.

    LAS CUATRO
        1ª  o, o, o, o        deja la apertura fijada
        2ª  o, h, o, h        introduce el máximo
        3ª  h, h, l, l        introduce el mínimo
        4ª  l, max(l,c), l, c deja el cierre fijado

    La cuarta necesita `max(l, c)` en el máximo: con `h` fijo daría una M1 cuyo
    máximo es menor que su cierre, y eso es una barra inválida.

NO SE RELLENAN LOS HUECOS
    El remuestreo del repo hace `dropna()`, así que su índice tiene huecos donde
    no hubo negociación. Se siembra solo lo que existe: inventar barras daría a
    MT5 precios que nunca se negociaron, que es justo lo que `drop_padding`
    existe para evitar.

SPREAD Y COMISIÓN EN CERO
    El coste en bps de config/costs.py se aplica después, en Python, con el
    mismo código que lo aplica a las operaciones del motor propio. El coste del
    repo es proporcional y el spread de MT5 es absoluto: sobre oro de 1.300 a
    3.000 los dos modelos divergen solos y esa divergencia se leería como un
    fallo del port.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# Cuántas M1 se emiten por cada barra del repo, y el minuto en el que va cada
# una dentro de su barra.
ESPACIADO_M1 = 4

# Formato del CSV que lee SembrarSimbolo.mq5.
COLUMNAS = ("timestamp", "open", "high", "low", "close", "volume")
FORMATO_FECHA = "%Y.%m.%d %H:%M"
# Decimales fijos: MQL5 parsea con StringToDouble, que lee "1e-05" como 1.
DECIMALES = 8


def expandir_a_m1(barras: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    """Cada barra → cuatro M1 que MT5 vuelve a agregar en la misma barra."""
    if barras.empty:
        return barras.copy()

    o = barras["open"].to_numpy(dtype=float)
    h = barras["high"].to_numpy(dtype=float)
    l = barras["low"].to_numpy(dtype=float)
    c = barras["close"].to_numpy(dtype=float)
    v = barras["volume"].to_numpy(dtype=float)

    cierre_alto = np.maximum(l, c)  # la cuarta no puede cerrar por encima de su máximo
    ceros = np.zeros_like(v)

    plan = (
        # open, high,        low, close, volume
        (o, o, o, o, v),
        (o, h, o, h, ceros),
        (h, h, l, l, ceros),
        (l, cierre_alto, l, c, ceros),
    )

    piezas = [
        pd.DataFrame(
            {"open": ap, "high": al, "low": ba, "close": ci, "volume": vol},
            index=barras.index + pd.Timedelta(minutes=minuto),
        )
        for minuto, (ap, al, ba, ci, vol) in enumerate(plan)
    ]
    m1 = pd.concat(piezas).sort_index()
    # El nombre del índice viaja al CSV como cabecera y vuelve al leerlo. Sin
    # fijarlo, la ida y vuelta no es una identidad.
    m1.index.name = COLUMNAS[0]
    return m1


def escribir_csv(m1: pd.DataFrame, destino: Path) -> Path:
    """Escribe el CSV que consume SembrarSimbolo.mq5."""
    destino = Path(destino)
    destino.parent.mkdir(parents=True, exist_ok=True)

    salida = m1.copy()
    salida.insert(0, "timestamp", salida.index.strftime(FORMATO_FECHA))
    salida.to_csv(
        destino,
        index=False,
        columns=list(COLUMNAS),
        float_format=f"%.{DECIMALES}f",
        encoding="ascii",
        lineterminator="\n",
    )
    return destino


def leer_csv(origen: Path) -> pd.DataFrame:
    """Lee de vuelta lo que escribió `escribir_csv`. Existe para el test."""
    df = pd.read_csv(origen, encoding="ascii")
    df["timestamp"] = pd.to_datetime(df["timestamp"], format=FORMATO_FECHA)
    return df.set_index("timestamp")[["open", "high", "low", "close", "volume"]]


def especificacion(symbol: str, barras: pd.DataFrame) -> dict:
    """Propiedades con las que se crea el símbolo personalizado.

    Los dígitos salen de los propios precios y no de una tabla por instrumento:
    una tabla se desincroniza en silencio cuando cambia la fuente de datos, y ya
    pasó una vez con el volumen (decisions/0037).
    """
    return {
        "name": f"{symbol.upper()}_TESIS",
        "digits": _digitos(barras),
        # El coste se aplica en Python; MT5 no cobra nada.
        "spread": 0,
        "commission": 0,
        "swap_long": 0.0,
        "swap_short": 0.0,
    }


def _digitos(barras: pd.DataFrame) -> int:
    """Decimales necesarios para no perder precisión al redondear."""
    precios = barras[["open", "high", "low", "close"]].to_numpy(dtype=float).ravel()
    for d in range(0, 9):
        if (precios.round(d) == precios).all():
            return d
    return 8
