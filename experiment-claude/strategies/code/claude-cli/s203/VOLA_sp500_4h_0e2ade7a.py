import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (5, 30, "int"),
    "k": (1.2, 3.0, "float"),
    "recovery_frac": (0.5, 0.85, "float"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, n, k, recovery_frac, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rango = high - low
    atr = rango.rolling(window=n, min_periods=n).mean()
    media_close = close.rolling(window=n, min_periods=n).mean()

    # posicion del cierre dentro del rango de su propia barra (0 = low, 1 = high)
    rango_seguro = rango.replace(0, np.nan)
    close_pos = (close - low) / rango_seguro

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["atr"] = atr
    out["media_close"] = media_close
    out["close_pos"] = close_pos
    out["umbral_rango"] = k * atr
    out["nivel_recuperacion"] = low + recovery_frac * rango
    return out


def generate_signals(df, n, k, recovery_frac, hold_max):
    ind = indicators(df, n, k, recovery_frac, hold_max)

    close = df["close"]

    rango_prev = ind["rango"].shift(1)
    atr_prev = ind["atr"].shift(1)
    close_prev = close.shift(1)
    nivel_recuperacion_prev = ind["nivel_recuperacion"].shift(1)
    media_close_prev = ind["media_close"].shift(1)

    barra_excepcional = rango_prev > k * atr_prev
    cierre_recuperado = close_prev > nivel_recuperacion_prev
    no_extension = close_prev < media_close_prev

    entries = barra_excepcional & cierre_recuperado & no_extension
    entries = entries.fillna(False)

    salida_por_media = close > ind["media_close"]
    salida_por_normalizacion = ind["rango"] < ind["atr"]

    exits = (salida_por_media | salida_por_normalizacion).fillna(False)

    # Salida forzada por tiempo maximo en posicion (hold_max barras)
    entry_idx = np.where(entries.values)[0]
    exit_forzada = np.zeros(len(df), dtype=bool)
    for idx in entry_idx:
        limite = idx + hold_max
        if limite < len(df):
            exit_forzada[limite] = True

    exits = exits | pd.Series(exit_forzada, index=df.index)

    return entries, exits