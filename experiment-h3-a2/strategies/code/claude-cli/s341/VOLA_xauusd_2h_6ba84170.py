import pandas as pd
import numpy as np

PARAM_SPACE = {
    "comp_len": (5, 30, "int"),
    "ref_len": (30, 150, "int"),
    "comp_pct": (10.0, 50.0, "float"),
    "exhaust_bars": (1, 5, "int"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, comp_len, ref_len, comp_pct, exhaust_bars, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    rng = high - low

    # Rango medio de las ultimas comp_len barras cerradas (incluye la actual,
    # que ya esta cerrada en el momento de evaluar la barra).
    comp_range_avg = rng.rolling(comp_len).mean()

    # Percentil del rango medio de compresion dentro de las ultimas ref_len
    # observaciones de comp_range_avg, calculado solo con datos pasados.
    def _pct_rank(window):
        if np.isnan(window[-1]):
            return np.nan
        last = window[-1]
        valid = window[~np.isnan(window)]
        if len(valid) == 0:
            return np.nan
        return 100.0 * (valid <= last).sum() / len(valid)

    comp_rank = comp_range_avg.rolling(ref_len, min_periods=ref_len).apply(
        _pct_rank, raw=True
    )

    # Maximo de los high y minimo de los low de las comp_len barras previas,
    # excluyendo la barra actual.
    prior_high_max = high.shift(1).rolling(comp_len).max()
    prior_low_min = low.shift(1).rolling(comp_len).min()

    body = close - open_
    bar_range = high - low
    body_ratio = body / bar_range.replace(0.0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["bar_range"] = rng
    out["comp_range_avg"] = comp_range_avg
    out["comp_rank"] = comp_rank
    out["prior_high_max"] = prior_high_max
    out["prior_low_min"] = prior_low_min
    out["body_ratio"] = body_ratio
    out["is_compressed"] = comp_rank < comp_pct
    out["breakout_level"] = prior_high_max
    return out


def generate_signals(df, comp_len, ref_len, comp_pct, exhaust_bars, hold_max):
    ind = indicators(df, comp_len, ref_len, comp_pct, exhaust_bars, hold_max)
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]

    is_compressed = ind["is_compressed"].fillna(False)
    breakout_level = ind["breakout_level"]
    body_ratio = ind["body_ratio"].fillna(0.0)

    has_body = (close > open_) & (body_ratio > 0.5)
    breaks_out = (close > breakout_level) & breakout_level.notna()

    entries = is_compressed & breaks_out & has_body
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    close_vals = close.to_numpy()
    low_vals = low.to_numpy()
    entries_vals = entries.to_numpy()
    prior_low_min_vals = ind["prior_low_min"].to_numpy()

    in_position = False
    bars_in_trade = 0
    stop_level = np.nan
    down_streak = 0
    prev_close_in_trade = np.nan

    exits_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_trade += 1

            cond_a = (not np.isnan(stop_level)) and (close_vals[i] < stop_level)

            cond_b = False
            if not np.isnan(prev_close_in_trade) and close_vals[i] < prev_close_in_trade:
                down_streak += 1
            else:
                down_streak = 0
            if down_streak >= exhaust_bars:
                cond_b = True

            cond_c = bars_in_trade >= hold_max

            if cond_a or cond_b or cond_c:
                exits_vals[i] = True
                in_position = False
                bars_in_trade = 0
                stop_level = np.nan
                down_streak = 0
                prev_close_in_trade = np.nan
            else:
                prev_close_in_trade = close_vals[i]

        if (not in_position) and entries_vals[i]:
            in_position = True
            bars_in_trade = 0
            stop_level = prior_low_min_vals[i]
            down_streak = 0
            prev_close_in_trade = close_vals[i]

    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits