import pandas as pd
import numpy as np

PARAM_SPACE = {
    "brk_n": (15, 60, "int"),
    "atr_n": (7, 30, "int"),
    "tr_mult": (1.0, 2.5, "float"),
    "trail_mult": (1.5, 5.0, "float"),
    "max_hold": (10, 80, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, brk_n, atr_n, tr_mult, trail_mult, max_hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    tr = _true_range(df)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    # Máximo de las 'brk_n' barras previas, excluyendo la actual
    prior_high_max = high.shift(1).rolling(brk_n, min_periods=brk_n).max()

    # ATR medido hasta la barra anterior (evita usar el TR de la barra actual en el filtro)
    atr_prev = atr.shift(1)

    breakout_level = prior_high_max
    tr_threshold = tr_mult * atr_prev

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr"] = atr
    out["atr_prev"] = atr_prev
    out["prior_high_max"] = prior_high_max
    out["tr_threshold"] = tr_threshold
    out["breakout_raw"] = high - breakout_level
    out["tr_expansion_raw"] = tr - tr_threshold
    return out


def generate_signals(df, brk_n, atr_n, tr_mult, trail_mult, max_hold):
    ind = indicators(df, brk_n, atr_n, tr_mult, trail_mult, max_hold)
    close = df["close"]

    breakout_cond = df["high"] > ind["prior_high_max"]
    expansion_cond = ind["true_range"] > ind["tr_threshold"]

    valid = ind["prior_high_max"].notna() & ind["atr_prev"].notna()

    entries = (breakout_cond & expansion_cond & valid).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    peak_close = -np.inf
    atr_values = ind["atr"].values
    close_values = close.values
    entries_values = entries.values

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            peak_close = max(peak_close, close_values[i])
            atr_i = atr_values[i]

            stop_hit = False
            if not np.isnan(atr_i):
                trail_level = peak_close - trail_mult * atr_i
                if close_values[i] < trail_level:
                    stop_hit = True

            time_hit = bars_held >= max_hold

            if stop_hit or time_hit:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                peak_close = -np.inf
                continue

        if not in_position and entries_values[i]:
            in_position = True
            entry_idx = i
            peak_close = close_values[i]

    return entries, exits