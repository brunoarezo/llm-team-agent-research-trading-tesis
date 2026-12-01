import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "rng_mult": (1.5, 4.0, "float"),
    "vol_mult": (1.5, 4.0, "float"),
    "close_pos": (0.15, 0.45, "float"),
    "tp_atr": (0.5, 3.0, "float"),
    "hold_bars": (4, 40, "int"),
}


def indicators(df, rng_mult, vol_mult, close_pos, tp_atr, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]
    prev_close = close.shift(1)

    bar_range = high - low

    # Mediana de las últimas 50 barras PREVIAS (excluye la barra actual para
    # no contaminar el umbral con la propia barra que se evalúa).
    median_range_50 = bar_range.rolling(window=50, min_periods=50).median().shift(1)
    median_volume_50 = volume.rolling(window=50, min_periods=50).median().shift(1)

    # Posición relativa del cierre dentro del rango de la barra: 0 = mínimo, 1 = máximo.
    close_pos_frac = (close - low) / bar_range.replace(0, np.nan)

    # ATR de 20 barras (True Range clásico, causal).
    tr = pd.concat(
        [
            bar_range,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_20 = tr.rolling(window=20, min_periods=20).mean()

    range_expansion = bar_range / median_range_50
    volume_expansion = volume / median_volume_50

    out = pd.DataFrame(
        {
            "bar_range": bar_range,
            "median_range_50": median_range_50,
            "range_expansion": range_expansion,
            "median_volume_50": median_volume_50,
            "volume_expansion": volume_expansion,
            "close_pos_frac": close_pos_frac,
            "atr_20": atr_20,
            "prev_close": prev_close,
        },
        index=df.index,
    )
    return out


def generate_signals(df, rng_mult, vol_mult, close_pos, tp_atr, hold_bars):
    ind = indicators(df, rng_mult, vol_mult, close_pos, tp_atr, hold_bars)

    condicion_rango = ind["bar_range"] > (rng_mult * ind["median_range_50"])
    condicion_tics = ind["volume_expansion"] > vol_mult
    condicion_cierre_bajo = ind["close_pos_frac"] < close_pos
    condicion_bajista = df["close"] < df["close"].shift(1)

    entries_raw = (
        condicion_rango
        & condicion_tics
        & condicion_cierre_bajo
        & condicion_bajista
    ).fillna(False)

    close = df["close"].to_numpy()
    atr = ind["atr_20"].to_numpy()
    entries_arr = entries_raw.to_numpy()

    n = len(df)
    exits_arr = np.zeros(n, dtype=bool)
    final_entries_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = 0.0
    entry_atr = 0.0
    entry_bar = -1

    for i in range(n):
        if in_position:
            bars_held = i - entry_bar
            target = entry_price + tp_atr * entry_atr
            reached_target = (not math.isnan(target)) and close[i] >= target
            if reached_target or bars_held >= hold_bars:
                exits_arr[i] = True
                in_position = False
        else:
            if entries_arr[i] and not math.isnan(atr[i]):
                final_entries_arr[i] = True
                in_position = True
                entry_price = close[i]
                entry_atr = atr[i]
                entry_bar = i

    entries = pd.Series(final_entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits