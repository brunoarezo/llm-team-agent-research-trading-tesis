import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "don_n": (10, 60, "int"),
    "atr_n": (7, 30, "int"),
    "pct_contrac": (0.2, 0.6, "float"),
    "trail_n": (5, 30, "int"),
    "stop_atr": (1.0, 4.0, "float"),
}


def _atr(high, low, close, n):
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


def indicators(df, don_n, atr_n, pct_contrac, trail_n, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Máximo/mínimo de Donchian excluyendo la barra actual
    donchian_high = high.shift(1).rolling(don_n, min_periods=don_n).max()
    donchian_low_trail = low.shift(1).rolling(trail_n, min_periods=trail_n).min()

    atr = _atr(high, low, close, atr_n)
    # Percentil móvil del ATR sobre las últimas 250 barras (solo pasado, incluye barra actual del ATR ya calculada)
    atr_percentile = atr.rolling(250, min_periods=50).apply(
        lambda x: (x < x[-1]).sum() / len(x), raw=True
    )
    # Contracción evaluada en la barra previa a la potencial ruptura
    atr_prev = atr.shift(1)
    atr_percentile_prev = atr_percentile.shift(1)

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low_trail"] = donchian_low_trail
    out["atr"] = atr
    out["atr_prev"] = atr_prev
    out["atr_percentile_prev"] = atr_percentile_prev
    out["contraction_threshold"] = pct_contrac
    return out


def generate_signals(df, don_n, atr_n, pct_contrac, trail_n, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    ind = indicators(df, don_n, atr_n, pct_contrac, trail_n, stop_atr)

    donchian_high = ind["donchian_high"]
    donchian_low_trail = ind["donchian_low_trail"]
    atr_percentile_prev = ind["atr_percentile_prev"]

    breakout = close > donchian_high
    contraction = atr_percentile_prev < pct_contrac

    raw_entry = breakout & contraction & donchian_high.notna() & atr_percentile_prev.notna()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_arr = close.values
    donchian_low_trail_arr = donchian_low_trail.values
    raw_entry_arr = raw_entry.values

    # ATR al momento de la entrada (para el stop duro), usando el ATR de la barra previa a la ruptura
    atr_at_entry_arr = ind["atr_prev"].values

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan

    for i in range(n):
        if not in_position:
            if raw_entry_arr[i]:
                entries[i] = True
                in_position = True
                entry_price = close_arr[i]
                entry_atr = atr_at_entry_arr[i]
        else:
            trail_stop_hit = (
                not math.isnan(donchian_low_trail_arr[i])
                and close_arr[i] < donchian_low_trail_arr[i]
            )
            hard_stop_hit = (
                not math.isnan(entry_atr)
                and close_arr[i] < (entry_price - stop_atr * entry_atr)
            )
            if trail_stop_hit or hard_stop_hit:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits