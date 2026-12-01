import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "w": (8, 60, "int"),
    "gap_lo": (0.3, 2.5, "float"),
    "g_band": (1.0, 5.0, "float"),
}


def _ad_line(df):
    rng = (df["high"] - df["low"]).clip(lower=1e-12)
    clv = (2 * df["close"] - df["high"] - df["low"]) / rng
    ad = (df["volume"] * clv).cumsum()
    return ad


def _atr(df, period=50):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    # ATR[t] = media de TR sobre t-1..t-50 (ventana cerrada, sin la barra actual)
    atr = tr.shift(1).rolling(window=period, min_periods=period).mean()
    return atr


def indicators(df, w, gap_lo, g_band):
    w = int(round(w))

    ad = _ad_line(df)
    atr = _atr(df, 50)

    # HH[t] = max(high[t-1..t-w]) ventana cerrada
    hh = df["high"].shift(1).rolling(window=w, min_periods=w).max()

    g = (hh - df["close"]) / atr.replace(0, np.nan)

    ad_max_window = ad.shift(1).rolling(window=w, min_periods=w).max()
    ad_min_window = ad.shift(1).rolling(window=w, min_periods=w).min()

    w_e = max(2, int(round(0.5 * w)))
    ad_min_window_exit = ad.shift(1).rolling(window=w_e, min_periods=w_e).min()

    close_min_window = df["close"].shift(1).rolling(window=w, min_periods=w).min()

    out = pd.DataFrame(index=df.index)
    out["ad"] = ad
    out["atr"] = atr
    out["hh"] = hh
    out["g"] = g
    out["ad_max_window"] = ad_max_window
    out["ad_min_window_exit"] = ad_min_window_exit
    out["close_min_window"] = close_min_window
    return out


def generate_signals(df, w, gap_lo, g_band):
    w = int(round(w))
    w_e = max(2, int(round(0.5 * w)))

    ind = indicators(df, w, gap_lo, g_band)

    ad = ind["ad"]
    g = ind["g"]
    ad_max_window = ind["ad_max_window"]
    ad_min_window_exit = ind["ad_min_window_exit"]
    close_min_window = ind["close_min_window"]

    hour = df.index.hour
    not_hour_22 = pd.Series(hour != 22, index=df.index)

    cond_ad_new_high = ad >= ad_max_window
    cond_gap_lo = g >= gap_lo
    cond_gap_hi = g <= (gap_lo + g_band)

    entry_signal = (
        not_hour_22
        & cond_ad_new_high
        & cond_gap_lo
        & cond_gap_hi
        & ad_max_window.notna()
        & g.notna()
    )

    # Salidas candidatas por reglas (1) y (2); regla (3) de tiempo se maneja
    # con bucle de estado porque depende de barras mantenidas por posicion.
    ad_reversal = ad <= ad_min_window_exit
    close_floor_break = df["close"] < close_min_window
    exit_signal_cond = (
        (ad_reversal & ad_min_window_exit.notna())
        | (close_floor_break & close_min_window.notna())
    )

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    entry_arr = entry_signal.to_numpy()
    exit_cond_arr = exit_signal_cond.to_numpy()

    in_position = False
    bars_held = 0
    max_hold = 16

    for i in range(n):
        if in_position:
            bars_held += 1
            if exit_cond_arr[i] or bars_held >= max_hold:
                exits[i] = True
                in_position = False
                bars_held = 0
            continue

        if entry_arr[i]:
            entries[i] = True
            in_position = True
            bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits