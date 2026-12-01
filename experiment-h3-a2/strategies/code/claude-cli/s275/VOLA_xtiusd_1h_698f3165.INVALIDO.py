import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_comp": (5, 30, "int"),      # ventana de compresion de rango / periodo ATR
    "k_comp": (0.2, 2.0, "float"), # umbral de compresion: rango < k_comp * ATR
    "k_vol": (1.0, 3.0, "float"),  # umbral de expansion de volumen/tics
    "stop_atr": (0.5, 5.0, "float"),  # multiplo de ATR para el trailing stop
    "hold_max": (5, 100, "int"),   # barras maximas en posicion
}


def indicators(df, n_comp, k_comp, k_vol, stop_atr, hold_max):
    n_comp = int(n_comp)
    hold_max = int(hold_max)

    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(n_comp).mean()
    # ATR conocido al cierre de la barra ANTERIOR: evita usar informacion
    # de la propia barra de decision para juzgar la compresion.
    atr_prev = atr.shift(1)

    # Rango del canal de las n_comp barras PREVIAS a la barra actual
    # (shift(1) excluye la barra en curso, evitando la contradiccion de
    # comparar close(t) contra un maximo que ya incluye a high(t)).
    range_comp = (high.rolling(n_comp).max() - low.rolling(n_comp).min()).shift(1)
    prior_high_max = high.rolling(n_comp).max().shift(1)
    prior_low_min = low.rolling(n_comp).min().shift(1)

    vol_sma = volume.rolling(n_comp).mean().shift(1)

    compression_ratio = range_comp / atr_prev
    volume_ratio = volume / vol_sma

    out = pd.DataFrame(
        {
            "atr": atr,
            "atr_prev": atr_prev,
            "range_comp": range_comp,
            "prior_high_max": prior_high_max,
            "prior_low_min": prior_low_min,
            "vol_sma": vol_sma,
            "compression_ratio": compression_ratio,
            "volume_ratio": volume_ratio,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_comp, k_comp, k_vol, stop_atr, hold_max):
    n_comp = int(n_comp)
    hold_max = int(hold_max)

    ind = indicators(df, n_comp, k_comp, k_vol, stop_atr, hold_max)

    close = df["close"]

    compression = ind["compression_ratio"] < k_comp
    breakout = close > ind["prior_high_max"]
    confirm = ind["volume_ratio"] > k_vol
    valid = ind["compression_ratio"].notna() & ind["volume_ratio"].notna() & ind["prior_high_max"].notna()

    raw_entry = (compression & breakout & confirm & valid).to_numpy()
    revert_exit = (close < ind["prior_low_min"]).to_numpy()

    close_vals = close.to_numpy()
    atr_prev_vals = ind["atr_prev"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    trail_high = -np.inf

    for i in range(n):
        if in_position:
            if close_vals[i] > trail_high:
                trail_high = close_vals[i]

            a_prev = atr_prev_vals[i]
            stop_level = trail_high - stop_atr * a_prev if not math.isnan(a_prev) else -np.inf

            bars_held = i - entry_idx
            hit_revert = bool(revert_exit[i])
            hit_stop = close_vals[i] < stop_level
            hit_time = bars_held >= hold_max

            if hit_revert or hit_stop or hit_time:
                exits[i] = True
                in_position = False
                trail_high = -np.inf
        else:
            if raw_entry[i]:
                entries[i] = True
                in_position = True
                entry_idx = i
                trail_high = close_vals[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits