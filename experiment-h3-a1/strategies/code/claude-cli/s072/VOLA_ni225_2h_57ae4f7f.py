import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "pct": (5.0, 40.0, "float"),
    "ma_n": (50, 200, "int"),
    "hold_bars": (3, 20, "int"),
    "break_mult": (1.3, 3.0, "float"),
}


def indicators(df, atr_n, pct, ma_n, hold_bars, break_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr_n_int = int(atr_n)
    atr_mean = true_range.rolling(atr_n_int, min_periods=atr_n_int).mean()

    lookback = 500
    min_p = max(atr_n_int * 2, 30)
    rolling_rank = atr_mean.rolling(lookback, min_periods=min_p).apply(
        lambda x: (x < x[-1]).sum() / len(x) * 100.0, raw=True
    )

    ma_n_int = int(ma_n)
    ma = close.rolling(ma_n_int, min_periods=ma_n_int).mean()

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["atr_mean"] = atr_mean
    out["compression_percentile"] = rolling_rank
    out["ma"] = ma
    return out


def generate_signals(df, atr_n, pct, ma_n, hold_bars, break_mult):
    ind = indicators(df, atr_n, pct, ma_n, hold_bars, break_mult)
    close = df["close"]

    atr_mean = ind["atr_mean"]
    comp_pct = ind["compression_percentile"]
    ma = ind["ma"]
    true_range = ind["true_range"]

    # Todas las condiciones deben evaluarse con la barra anterior ya cerrada
    atr_mean_prev = atr_mean.shift(1)
    comp_pct_prev = comp_pct.shift(1)
    ma_prev = ma.shift(1)
    close_prev = close.shift(1)

    entry_condition = (
        (comp_pct_prev < pct)
        & (close_prev > ma_prev)
        & comp_pct_prev.notna()
        & ma_prev.notna()
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    hold_bars_int = int(hold_bars)
    in_position = False
    bars_in_trade = 0
    ref_atr_mean = np.nan

    tr_values = true_range.values
    entry_cond_values = entry_condition.values

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            broke_out = (
                not np.isnan(ref_atr_mean)
                and not np.isnan(tr_values[i])
                and tr_values[i] > break_mult * ref_atr_mean
            )
            if bars_in_trade >= hold_bars_int or broke_out:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0
                ref_atr_mean = np.nan
                continue

        if not in_position and entry_cond_values[i]:
            entries.iloc[i] = True
            in_position = True
            bars_in_trade = 0
            ref_atr_mean = atr_mean_prev.iloc[i]

    return entries, exits