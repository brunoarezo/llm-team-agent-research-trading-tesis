import pandas as pd
import numpy as np

PARAM_SPACE = {
    "comp_n": (5, 30, "int"),
    "look_n": (50, 300, "int"),
    "q_comp": (0.10, 0.50, "float"),
    "exp_mult": (1.2, 3.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, comp_n, look_n, q_comp, exp_mult, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    range_hl = high - low
    range_hc = (high - prev_close).abs()
    range_lc = (low - prev_close).abs()
    tr = pd.concat([range_hl, range_hc, range_lc], axis=1).max(axis=1)

    atr_corto = tr.rolling(window=comp_n, min_periods=comp_n).mean()
    atr_quantile = atr_corto.rolling(window=look_n, min_periods=look_n).quantile(q_comp)
    compression = (atr_corto < atr_quantile).astype(float)

    denom = (high - low).replace(0.0, np.nan)
    close_pos = (close - low) / denom

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr_corto"] = atr_corto
    out["atr_quantile"] = atr_quantile
    out["compression"] = compression
    out["close_pos"] = close_pos
    return out


def generate_signals(df, comp_n, look_n, q_comp, exp_mult, hold_max):
    ind = indicators(df, comp_n, look_n, q_comp, exp_mult, hold_max)

    tr = ind["tr"]
    atr_corto = ind["atr_corto"]
    atr_corto_prev = atr_corto.shift(1)
    compression_prev = ind["compression"].shift(1)
    close_pos = ind["close_pos"]

    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]

    entry_cond = (
        (compression_prev == 1.0)
        & (tr > exp_mult * atr_corto_prev)
        & (close > open_)
        & (close_pos > 0.70)
    ).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_cond_arr = entry_cond.to_numpy()
    atr_corto_arr = atr_corto.to_numpy()
    high_arr = high.to_numpy()
    low_arr = low.to_numpy()
    close_arr = close.to_numpy()

    in_position = False
    stop_level = np.nan
    highest_close = np.nan
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            if close_arr[i] > highest_close:
                highest_close = close_arr[i]

            exit_now = False

            if low_arr[i] <= stop_level:
                exit_now = True

            if not exit_now and not np.isnan(atr_corto_arr[i]):
                trailing_stop = highest_close - 2.0 * atr_corto_arr[i]
                if close_arr[i] <= trailing_stop:
                    exit_now = True

            if not exit_now and bars_held >= hold_max:
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False
                stop_level = np.nan
                highest_close = np.nan
                bars_held = 0
                continue

        if not in_position and entry_cond_arr[i]:
            entries.iloc[i] = True
            in_position = True
            stop_level = low_arr[i]
            highest_close = close_arr[i]
            bars_held = 0

    return entries, exits