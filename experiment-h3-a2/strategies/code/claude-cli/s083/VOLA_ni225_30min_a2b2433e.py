import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (5, 30, "int"),
    "k_exp": (1.0, 3.0, "float"),
    "frac_rec": (0.2, 0.8, "float"),
    "exit_k": (0.3, 2.5, "float"),
    "max_bars": (4, 40, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    hl = df["high"] - df["low"]
    hc = (df["high"] - prev_close).abs()
    lc = (df["low"] - prev_close).abs()
    tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    return tr


def indicators(df, n_atr, k_exp, frac_rec, exit_k, max_bars):
    tr = _true_range(df)
    atr = tr.rolling(n_atr, min_periods=n_atr).mean().shift(1)

    sma = df["close"].rolling(n_atr, min_periods=n_atr).mean().shift(1)

    rng = df["high"] - df["low"]
    rng_safe = rng.replace(0.0, np.nan)
    recovery = (df["close"] - df["low"]) / rng_safe

    is_first_bar_of_day = df.index.to_series().dt.date != df.index.to_series().dt.date.shift(1)

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr"] = atr
    out["sma"] = sma
    out["recovery"] = recovery
    out["is_first_bar_of_day"] = is_first_bar_of_day.astype(float)
    out["expansion_ratio"] = tr / atr
    out["below_sma"] = (df["close"] < sma).astype(float)
    return out


def generate_signals(df, n_atr, k_exp, frac_rec, exit_k, max_bars):
    ind = indicators(df, n_atr, k_exp, frac_rec, exit_k, max_bars)

    tr = ind["tr"]
    atr = ind["atr"]
    sma = ind["sma"]
    recovery = ind["recovery"]
    is_first_bar_of_day = ind["is_first_bar_of_day"].astype(bool)

    not_gap_bar = ~is_first_bar_of_day

    cond_expansion = tr > (k_exp * atr)
    cond_bearish = df["close"] < df["open"]
    cond_recovered = recovery > frac_rec
    cond_below_sma = df["close"] < sma

    valid = atr.notna() & sma.notna() & recovery.notna()

    entries = (
        not_gap_bar
        & cond_expansion
        & cond_bearish
        & cond_recovered
        & cond_below_sma
        & valid
    ).fillna(False)

    n = len(df)
    close = df["close"].to_numpy()
    low = df["low"].to_numpy()
    sma_arr = sma.to_numpy()
    atr_arr = atr.to_numpy()
    entries_arr = entries.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    entry_low = np.nan
    entry_atr = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            exit_now = False

            if not np.isnan(sma_arr[i]) and close[i] >= sma_arr[i]:
                exit_now = True

            if not exit_now and not np.isnan(entry_atr):
                if close[i] - entry_price >= exit_k * entry_atr:
                    exit_now = True

            if not exit_now and not np.isnan(entry_atr):
                if close[i] <= entry_low - (0.0 * entry_atr) and False:
                    pass

            if not exit_now and not np.isnan(entry_atr):
                stop_k = 1.0
                if close[i] < entry_low - stop_k * entry_atr:
                    exit_now = True

            if not exit_now and bars_held >= max_bars:
                exit_now = True

            if exit_now:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                entry_low = np.nan
                entry_atr = np.nan
            else:
                if entries_arr[i]:
                    entries_arr[i] = False
        else:
            if entries_arr[i]:
                in_position = True
                entry_idx = i
                entry_price = close[i]
                entry_low = low[i]
                entry_atr = atr_arr[i]

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits