import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_short": (5, 20, "int"),
    "atr_long": (30, 100, "int"),
    "comp_ratio": (0.4, 0.9, "float"),
    "don_n": (10, 60, "int"),
    "hold_max": (5, 60, "int"),
}


def _atr(df, n):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


def indicators(df, atr_short, atr_long, comp_ratio, don_n, hold_max):
    atr_s = _atr(df, atr_short)
    atr_l = _atr(df, atr_long)
    ratio = atr_s / atr_l
    compression = ratio < comp_ratio

    donchian_high = df["high"].rolling(don_n, min_periods=don_n).max()
    donchian_low = df["low"].rolling(don_n, min_periods=don_n).min()

    vol_median = df["volume"].rolling(100, min_periods=100).median()
    vol_confirm = df["volume"] > vol_median

    out = pd.DataFrame(index=df.index)
    out["atr_short"] = atr_s
    out["atr_long"] = atr_l
    out["ratio"] = ratio
    out["compression"] = compression
    out["donchian_high"] = donchian_high
    out["donchian_low"] = donchian_low
    out["vol_median"] = vol_median
    out["vol_confirm"] = vol_confirm
    return out


def generate_signals(df, atr_short, atr_long, comp_ratio, don_n, hold_max):
    ind = indicators(df, atr_short, atr_long, comp_ratio, don_n, hold_max)

    close = df["close"]

    # (a) compresión presente en la barra PREVIA cerrada
    compression_prev = ind["compression"].shift(1).fillna(False)

    # (b) close de la barra actual (ya cerrada) supera el máximo de don_n barras
    # calculado ANTES de esta barra (usando el máximo previo, no incluyendo la actual)
    donchian_high_prev = ind["donchian_high"].shift(1)
    breakout_up = close > donchian_high_prev

    # (c) volumen confirmado en la barra actual
    vol_ok = ind["vol_confirm"].fillna(False)

    entries = (compression_prev & breakout_up & vol_ok).fillna(False)

    # Salidas
    donchian_low_prev = ind["donchian_low"].shift(1)
    exit_donchian = close < donchian_low_prev

    atr_s = ind["atr_short"]

    n = len(df)
    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    atr_arr = atr_s.to_numpy()
    exit_don_arr = exit_donchian.fillna(False).to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = 0
    running_max = -np.inf

    for i in range(n):
        if in_position:
            running_max = max(running_max, close_arr[i])
            bars_held = i - entry_idx

            atr_ref = atr_arr[i]
            trail_stop = (
                not np.isnan(atr_ref) and (running_max - close_arr[i]) > 1.5 * atr_ref
            )

            should_exit = bool(exit_don_arr[i]) or trail_stop or (bars_held >= hold_max)

            if should_exit:
                exits_arr[i] = True
                in_position = False

        if not in_position and entries_arr[i]:
            in_position = True
            entry_idx = i
            running_max = close_arr[i]

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits