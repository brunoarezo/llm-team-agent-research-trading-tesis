import numpy as np
import pandas as pd

PARAM_SPACE = {
    "periodo": (5, 30, "int"),      # ventana para media movil y ATR
    "k": (1.0, 3.5, "float"),       # multiplicador de ATR para el umbral de reversion
    "hold_bars": (3, 30, "int"),    # barras maximas en posicion antes de salida forzada
    "tercio": (0.15, 0.5, "float"), # fraccion superior del rango high-low que confirma agotamiento
}


def indicators(df, periodo, k, hold_bars, tercio):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prev_close = close.shift(1)

    # True range con barras ya cerradas (prev_close es informacion pasada)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    ma = close.rolling(window=periodo, min_periods=periodo).mean()
    atr = tr.rolling(window=periodo, min_periods=periodo).mean()

    threshold = ma - k * atr

    rango = high - low
    # posicion del cierre dentro del rango high-low de su propia barra (0 = low, 1 = high)
    bar_range_pos = pd.Series(
        np.where(rango > 0, (close - low) / rango.replace(0, np.nan), 0.5),
        index=df.index,
    )
    bar_range_pos = bar_range_pos.fillna(0.5)

    out = pd.DataFrame(
        {
            "tr": tr,
            "ma": ma,
            "atr": atr,
            "threshold": threshold,
            "bar_range_pos": bar_range_pos,
        },
        index=df.index,
    )
    return out


def generate_signals(df, periodo, k, hold_bars, tercio):
    close = df["close"]
    ind = indicators(df, periodo, k, hold_bars, tercio)

    ma = ind["ma"]
    threshold = ind["threshold"]
    bar_range_pos = ind["bar_range_pos"]

    entry_cond = (close < threshold) & (bar_range_pos <= tercio) & ma.notna() & threshold.notna()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1

    entry_cond_arr = entry_cond.to_numpy()
    close_arr = close.to_numpy()
    ma_arr = ma.to_numpy()

    for i in range(n):
        if not in_position:
            if entry_cond_arr[i]:
                entries[i] = True
                in_position = True
                entry_idx = i
        else:
            recovered = (not np.isnan(ma_arr[i])) and (close_arr[i] >= ma_arr[i])
            timed_out = (i - entry_idx) >= hold_bars
            if recovered or timed_out:
                exits[i] = True
                in_position = False
                entry_idx = -1

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits