import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ma_tendencia": (60, 220, "int"),
    "k_profundidad": (0.5, 2.5, "float"),
    "umbral_absorcion": (0.5, 0.8, "float"),
    "k_stop": (1.5, 4.0, "float"),
    "hold_max": (10, 40, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df, ma_tendencia, k_profundidad, umbral_absorcion, k_stop, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma = close.rolling(ma_tendencia, min_periods=ma_tendencia).mean()
    ma_ref = ma.shift(ma_tendencia)
    pendiente_positiva = ma > ma_ref

    # Ventana de ATR derivada de ma_tendencia (sin crear un parámetro extra):
    # cuanto más larga la media de tendencia, más larga la ventana de volatilidad.
    atr_window = max(5, ma_tendencia // 4)
    tr = _true_range(df)
    atr = tr.rolling(atr_window, min_periods=atr_window).mean()

    profundidad = (ma - close) / atr.replace(0, np.nan)

    rango = (high - low)
    absorcion = (close - low) / rango.replace(0, np.nan)
    absorcion = absorcion.fillna(0.0)

    regimen_tendencia = (close > ma) & pendiente_positiva
    distancia_stop = (ma - close) / atr.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["ma_tendencia"] = ma
    out["ma_ref"] = ma_ref
    out["pendiente_positiva"] = pendiente_positiva.astype(float)
    out["atr"] = atr
    out["profundidad_retroceso"] = profundidad
    out["absorcion"] = absorcion
    out["regimen_tendencia"] = regimen_tendencia.astype(float)
    out["distancia_stop_atr"] = distancia_stop
    return out


def generate_signals(df, ma_tendencia, k_profundidad, umbral_absorcion, k_stop, hold_max):
    ind = indicators(df, ma_tendencia, k_profundidad, umbral_absorcion, k_stop, hold_max)

    close = df["close"]
    ma = ind["ma_tendencia"]
    atr = ind["atr"]
    regimen = ind["regimen_tendencia"] > 0.5
    profundidad = ind["profundidad_retroceso"]
    absorcion = ind["absorcion"]

    base_entry = (
        regimen
        & (profundidad > k_profundidad)
        & (absorcion > umbral_absorcion)
        & ma.notna()
        & atr.notna()
    )

    exit_reentrada = close > ma
    exit_stop = (close < (ma - k_stop * atr)) & ma.notna() & atr.notna()

    base_entry_arr = base_entry.to_numpy()
    exit_reentrada_arr = exit_reentrada.fillna(False).to_numpy()
    exit_stop_arr = exit_stop.fillna(False).to_numpy()

    n = len(df)
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if not in_position:
            if base_entry_arr[i]:
                entries_arr[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            cond_exit = exit_reentrada_arr[i] or exit_stop_arr[i] or (bars_held >= hold_max)
            if cond_exit:
                exits_arr[i] = True
                in_position = False

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits