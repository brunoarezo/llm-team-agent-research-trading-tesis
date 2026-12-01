import numpy as np
import pandas as pd

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "rango_mult": (1.5, 4.0, "float"),
    "hold_max": (3, 20, "int"),
    "stop_atr": (0.2, 2.0, "float"),
}


def indicators(df, atr_n, rango_mult, hold_max, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    # ATR de referencia: media de las TR de las atr_n barras previas,
    # sin incluir la barra actual (conocida antes del cierre de esa barra).
    atr = true_range.rolling(atr_n).mean().shift(1)

    prev_tr = true_range.shift(1)
    prev_atr = atr.shift(1)
    prev_body = close.shift(1) - open_.shift(1)

    range_ratio = true_range / atr
    prev_range_ratio = prev_tr / prev_atr

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["atr"] = atr
    out["prev_tr"] = prev_tr
    out["prev_atr"] = prev_atr
    out["prev_body"] = prev_body
    out["range_ratio"] = range_ratio
    out["prev_range_ratio"] = prev_range_ratio
    out["rango_mult"] = rango_mult
    out["hold_max"] = hold_max
    out["stop_atr"] = stop_atr
    return out


def generate_signals(df, atr_n, rango_mult, hold_max, stop_atr):
    ind = indicators(df, atr_n, rango_mult, hold_max, stop_atr)

    close = df["close"]
    high = df["high"]
    low = df["low"]

    true_range = ind["true_range"]
    atr = ind["atr"]
    prev_tr = ind["prev_tr"]
    prev_atr = ind["prev_atr"]
    prev_body = ind["prev_body"]
    prev_low = low.shift(1)
    prev_high = high.shift(1)

    cond_capitulacion = (prev_body < 0) & (prev_tr > rango_mult * prev_atr)
    cond_contraccion = (true_range < atr) & (close > prev_low)

    raw_entries = (cond_capitulacion & cond_contraccion).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    prev_low_vals = prev_low.values
    prev_high_vals = prev_high.values
    atr_vals = atr.values
    raw_entries_vals = raw_entries.values

    in_position = False
    bars_held = 0
    ref_high = np.nan
    ref_low = np.nan
    entry_atr = np.nan

    for i in range(n):
        if not in_position:
            if raw_entries_vals[i]:
                in_position = True
                bars_held = 0
                ref_high = prev_high_vals[i]
                ref_low = prev_low_vals[i]
                entry_atr = atr_vals[i]
                entries.iloc[i] = True
        else:
            bars_held += 1
            exit_now = False

            if not np.isnan(ref_high) and close_vals[i] > ref_high:
                exit_now = True
            elif bars_held >= hold_max:
                exit_now = True
            elif not np.isnan(ref_low) and not np.isnan(entry_atr):
                stop_level = ref_low - stop_atr * entry_atr
                if close_vals[i] < stop_level:
                    exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
                ref_high = np.nan
                ref_low = np.nan
                entry_atr = np.nan

    return entries, exits