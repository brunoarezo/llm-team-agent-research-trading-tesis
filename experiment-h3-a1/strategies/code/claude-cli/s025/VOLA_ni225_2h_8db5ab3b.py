import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (5, 30, "int"),
    "k_exp": (1.2, 4.0, "float"),
    "pct_bajo": (0.05, 0.45, "float"),
    "k_norm": (0.4, 1.2, "float"),
    "max_barras": (3, 30, "int"),
}


def indicators(df, n_atr, k_exp, pct_bajo, k_norm, max_barras):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(n_atr, min_periods=n_atr).mean()

    tr_prev1 = tr.shift(1)
    atr_prev2 = atr.shift(2)

    close_prev1 = close.shift(1)
    low_prev1 = low.shift(1)
    high_prev1 = high.shift(1)

    rng_prev1 = (high_prev1 - low_prev1).replace(0, np.nan)
    close_pos_prev1 = (close_prev1 - low_prev1) / rng_prev1

    expansion_ratio = tr_prev1 / atr_prev2.replace(0, np.nan)

    atr_shift1 = atr.shift(1)

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr"] = atr
    out["atr_shift1"] = atr_shift1
    out["tr_prev1"] = tr_prev1
    out["atr_prev2"] = atr_prev2
    out["expansion_ratio"] = expansion_ratio
    out["close_pos_prev1"] = close_pos_prev1
    out["high_prev1"] = high_prev1
    return out


def generate_signals(df, n_atr, k_exp, pct_bajo, k_norm, max_barras):
    ind = indicators(df, n_atr, k_exp, pct_bajo, k_norm, max_barras)
    n = len(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    high = df["high"].values
    atr = ind["atr"].values
    atr_shift1 = ind["atr_shift1"].values
    expansion_ratio = ind["expansion_ratio"].values
    close_pos_prev1 = ind["close_pos_prev1"].values
    high_prev1 = ind["high_prev1"].values

    valid_entry = (
        ~np.isnan(expansion_ratio)
        & ~np.isnan(close_pos_prev1)
        & (expansion_ratio > k_exp)
        & (close_pos_prev1 < pct_bajo)
    )

    in_position = False
    atr_entry = np.nan
    expansion_high = np.nan
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1

            cond_contraction = (
                not np.isnan(atr[i])
                and not np.isnan(atr_entry)
                and atr[i] < k_norm * atr_entry
            )
            cond_breakout = (
                not np.isnan(high[i])
                and not np.isnan(expansion_high)
                and high[i] > expansion_high
            )
            cond_maxbars = bars_in_trade >= max_barras

            if cond_contraction or cond_breakout or cond_maxbars:
                exits.iat[i] = True
                in_position = False
                atr_entry = np.nan
                expansion_high = np.nan
                bars_in_trade = 0
                continue

        if not in_position:
            if (
                valid_entry[i]
                and not np.isnan(atr_shift1[i])
                and not np.isnan(high_prev1[i])
            ):
                entries.iat[i] = True
                in_position = True
                atr_entry = atr_shift1[i]
                expansion_high = high_prev1[i]
                bars_in_trade = 0

    return entries, exits