import pandas as pd
import numpy as np

# Numero de sesiones historicas usadas para el rango diario tipico.
# Se deja fijo (no es parametro libre) porque no determina la logica de
# entrada/salida, solo estabiliza la medida de referencia del rango.
_DIA_N = 20

PARAM_SPACE = {
    "entry_hour": (14, 23, "int"),   # hora (0-23) del tramo final de contado EEUU
    "exit_hour": (0, 12, "int"),     # hora (0-23) del tramo inicial de contado EEUU siguiente
    "dia_mult": (0.1, 2.5, "float"), # multiplicador sobre la mediana del rango diario
    "ma_n": (20, 200, "int"),        # periodo de la media movil de regimen (barras 1h)
    "hold_max": (4, 40, "int"),      # barras maximas en posicion si no aparece exit_hour
}


def _build_intermedios(df, entry_hour, exit_hour, dia_mult, ma_n):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Clave de dia (fecha sin hora) para identificar la sesion de cada barra.
    day_key = df.index.normalize()

    # Cierre de la primera barra horaria de cada dia = "apertura de contado".
    # Dentro de un mismo dia, este valor ya ocurrio cronologicamente antes
    # (o es la propia barra, en la primera barra del dia), por lo que no hay
    # informacion futura involucrada.
    session_open = close.groupby(day_key).transform("first")

    # Rango diario (high-low) por sesion completa, usando solo dias PASADOS:
    # se desplaza un dia (shift(1)) antes de tomar la mediana, de modo que el
    # dia en curso nunca participa en su propio umbral.
    daily_high = high.resample("D").max()
    daily_low = low.resample("D").min()
    daily_range = (daily_high - daily_low).dropna()
    median_range_daily = daily_range.shift(1).rolling(_DIA_N, min_periods=_DIA_N).median()
    median_range = pd.Series(
        median_range_daily.reindex(day_key).to_numpy(), index=df.index
    )

    # Movimiento de la sesion hasta la barra actual, en puntos.
    day_move = close - session_open
    threshold = dia_mult * median_range

    # Media movil de regimen de largo plazo sobre barras horarias.
    ma = close.rolling(ma_n, min_periods=ma_n).mean()

    hours = pd.Series(df.index.hour, index=df.index)

    adverse = (day_move < 0) & (day_move.abs() > threshold)
    regime = close > ma

    return {
        "session_open": session_open,
        "day_move": day_move,
        "median_range": median_range,
        "threshold": threshold,
        "ma": ma,
        "hours": hours,
        "adverse": adverse,
        "regime": regime,
    }


def indicators(df, entry_hour, exit_hour, dia_mult, ma_n, hold_max):
    parts = _build_intermedios(df, entry_hour, exit_hour, dia_mult, ma_n)
    hours = parts["hours"]

    is_entry_hour = (hours == entry_hour).astype(float)
    is_exit_hour = (hours == exit_hour).astype(float)

    out = pd.DataFrame(
        {
            "session_open": parts["session_open"],
            "day_move": parts["day_move"],
            "median_range": parts["median_range"],
            "threshold": parts["threshold"],
            "ma": parts["ma"],
            "adverse": parts["adverse"].astype(float),
            "regime": parts["regime"].astype(float),
            "is_entry_hour": is_entry_hour,
            "is_exit_hour": is_exit_hour,
        },
        index=df.index,
    )
    return out


def generate_signals(df, entry_hour, exit_hour, dia_mult, ma_n, hold_max):
    parts = _build_intermedios(df, entry_hour, exit_hour, dia_mult, ma_n)
    hours = parts["hours"].to_numpy()

    entry_raw = (
        parts["adverse"].to_numpy()
        & parts["regime"].to_numpy()
        & (hours == entry_hour)
    )

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    # Recorrido estrictamente hacia adelante en el tiempo: en cada barra solo
    # se usa el estado acumulado hasta ese punto (posicion abierta o no,
    # barras mantenidas), nunca informacion de barras futuras.
    for i in range(n):
        if in_position:
            bars_held += 1
            if hours[i] == exit_hour or bars_held >= hold_max:
                exits[i] = True
                in_position = False
                bars_held = 0
        else:
            if entry_raw[i]:
                entries[i] = True
                in_position = True
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits