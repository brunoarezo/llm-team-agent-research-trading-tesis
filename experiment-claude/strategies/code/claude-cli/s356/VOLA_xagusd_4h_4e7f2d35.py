import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_vol": (10, 40, "int"),
    "lookback": (30, 150, "int"),
    "pct_low": (0.05, 0.40, "float"),
    "range_mult": (1.1, 2.5, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, n_vol, lookback, pct_low, range_mult, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    log_ret = np.log(close / close.shift(1))
    sigma = log_ret.rolling(n_vol).std()

    # percentil rank de sigma dentro de 'lookback' valores pasados (incluye actual)
    def pct_rank(x):
        if np.isnan(x[-1]):
            return np.nan
        valid = x[~np.isnan(x)]
        if len(valid) == 0:
            return np.nan
        return (valid < x[-1]).sum() / len(valid)

    sigma_pct = sigma.rolling(lookback).apply(pct_rank, raw=True)

    # maximo de las n_vol barras previas, excluyendo la actual
    prev_high_max = high.shift(1).rolling(n_vol).max()

    # rango verdadero (true range)
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    tr_avg_prev = tr.shift(1).rolling(n_vol).mean()

    sma_n = close.rolling(n_vol).mean()

    out = pd.DataFrame({
        "sigma": sigma,
        "sigma_pct": sigma_pct,
        "sigma_pct_prev": sigma_pct.shift(1),
        "prev_high_max": prev_high_max,
        "true_range": tr,
        "tr_avg_prev": tr_avg_prev,
        "sma_n": sma_n,
    }, index=df.index)

    return out


def generate_signals(df, n_vol, lookback, pct_low, range_mult, hold_max):
    close = df["close"]
    ind = indicators(df, n_vol, lookback, pct_low, range_mult, hold_max)

    compresion_previa = ind["sigma_pct_prev"] < pct_low
    ruptura_cierre = close > ind["prev_high_max"]
    expansion_real = ind["true_range"] > (range_mult * ind["tr_avg_prev"])

    entries = compresion_previa & ruptura_cierre & expansion_real
    entries = entries.fillna(False)

    valid = ind["sigma_pct_prev"].notna() & ind["prev_high_max"].notna() & ind["tr_avg_prev"].notna()
    entries = entries & valid

    n = len(df)
    exits = pd.Series(False, index=df.index)

    sma_n = ind["sma_n"]
    breakout_level = ind["prev_high_max"]

    in_position = False
    bars_in_pos = 0
    entry_breakout_level = np.nan

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    sma_arr = sma_n.to_numpy()
    breakout_arr = breakout_level.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            cond_sma = (not np.isnan(sma_arr[i])) and close_arr[i] < sma_arr[i]
            cond_hold = bars_in_pos >= hold_max
            cond_level = (not np.isnan(entry_breakout_level)) and close_arr[i] < entry_breakout_level

            if cond_sma or cond_hold or cond_level:
                exits_arr[i] = True
                in_position = False
                bars_in_pos = 0
                entry_breakout_level = np.nan
                continue

        if (not in_position) and entries_arr[i]:
            in_position = True
            bars_in_pos = 0
            entry_breakout_level = breakout_arr[i]

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits