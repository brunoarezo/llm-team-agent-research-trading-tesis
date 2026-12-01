import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "don_n": (10, 60, "int"),        # lookback Donchian de ruptura (barras)
    "atr_n": (5, 30, "int"),         # periodo del ATR de volatilidad
    "ratio": (0.3, 0.9, "float"),    # umbral de compresión: ATR_prev < ratio * ATR_media100
    "exit_n": (5, 40, "int"),        # lookback Donchian de salida
    "hold_max": (10, 150, "int"),    # barras máximas en posición
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, don_n, atr_n, ratio, exit_n, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Donchian de entrada: máximo de las últimas don_n barras, excluyendo la actual
    donchian_high = high.rolling(don_n).max().shift(1)

    # ATR con datos hasta la barra actual (incluida)
    tr = _true_range(df)
    atr = tr.rolling(atr_n).mean()

    # ATR "de la barra anterior a la ruptura"
    atr_prev = atr.shift(1)

    # Media del ATR de las últimas 100 barras, medida también sin usar la barra actual
    atr_avg100 = atr_prev.rolling(100).mean()

    # Donchian de salida: mínimo de las últimas exit_n barras, excluyendo la actual
    donchian_low_exit = low.rolling(exit_n).min().shift(1)

    hold_max_col = pd.Series(float(hold_max), index=df.index)

    out = pd.DataFrame(
        {
            "close": close,
            "donchian_high": donchian_high,
            "atr": atr,
            "atr_prev": atr_prev,
            "atr_avg100": atr_avg100,
            "donchian_low_exit": donchian_low_exit,
            "hold_max": hold_max_col,
        },
        index=df.index,
    )
    return out


def generate_signals(df, don_n, atr_n, ratio, exit_n, hold_max):
    ind = indicators(df, don_n, atr_n, ratio, exit_n, hold_max)

    n = len(df)
    # Copias explícitas en arrays propios (evita "assignment destination is read-only",
    # que ocurre al mutar vistas de numpy derivadas directamente de un DataFrame/Series).
    close = np.array(ind["close"].to_numpy(), dtype=float, copy=True)
    donchian_high = np.array(ind["donchian_high"].to_numpy(), dtype=float, copy=True)
    atr_prev = np.array(ind["atr_prev"].to_numpy(), dtype=float, copy=True)
    atr_avg100 = np.array(ind["atr_avg100"].to_numpy(), dtype=float, copy=True)
    donchian_low_exit = np.array(ind["donchian_low_exit"].to_numpy(), dtype=float, copy=True)

    valid_entry = (
        ~np.isnan(donchian_high)
        & ~np.isnan(atr_prev)
        & ~np.isnan(atr_avg100)
    )
    raw_entry = valid_entry.copy()
    raw_entry &= close > donchian_high
    raw_entry &= atr_prev < (ratio * atr_avg100)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            exit_cond = False
            if not np.isnan(donchian_low_exit[i]) and close[i] < donchian_low_exit[i]:
                exit_cond = True
            if bars_held >= hold_max:
                exit_cond = True
            if exit_cond:
                exits[i] = True
                in_position = False
                bars_held = 0
        else:
            if raw_entry[i]:
                entries[i] = True
                in_position = True
                bars_held = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s