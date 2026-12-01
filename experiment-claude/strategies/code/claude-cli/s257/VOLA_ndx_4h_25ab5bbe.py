import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_comp": (3, 15, "int"),
    "lookback": (60, 400, "int"),
    "pct_comp": (0.05, 0.35, "float"),
    "hold_bars": (2, 12, "int"),
    "exp_mult": (1.3, 3.2, "float"),
}


def _rolling_pctile_rank(series, window):
    def f(x):
        last = x[-1]
        if np.isnan(last):
            return np.nan
        valid = x[~np.isnan(x)]
        if len(valid) == 0:
            return np.nan
        return np.sum(valid <= last) / len(valid)

    return series.rolling(window, min_periods=window).apply(f, raw=True)


def indicators(df, n_comp, lookback, pct_comp, hold_bars, exp_mult):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    rng = high - low

    vol_comp = volume.shift(1).rolling(n_comp, min_periods=n_comp).mean()
    range_comp = rng.shift(1).rolling(n_comp, min_periods=n_comp).mean()

    vol_comp_pctile = _rolling_pctile_rank(vol_comp, lookback)
    range_comp_q33 = range_comp.rolling(lookback, min_periods=lookback).quantile(1 / 3)

    range_lookback_mean = rng.rolling(lookback, min_periods=lookback).mean().shift(1)

    reactivation_vol = volume - vol_comp
    reactivation_body = close - open_

    out = pd.DataFrame(
        {
            "range": rng,
            "vol_comp": vol_comp,
            "vol_comp_pctile": vol_comp_pctile,
            "range_comp": range_comp,
            "range_comp_q33": range_comp_q33,
            "range_lookback_mean": range_lookback_mean,
            "reactivation_vol": reactivation_vol,
            "reactivation_body": reactivation_body,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_comp, lookback, pct_comp, hold_bars, exp_mult):
    ind = indicators(df, n_comp, lookback, pct_comp, hold_bars, exp_mult)

    open_ = df["open"].values
    close = df["close"].values
    volume = df["volume"].values

    vol_comp = ind["vol_comp"].values
    vol_comp_pctile = ind["vol_comp_pctile"].values
    range_comp = ind["range_comp"].values
    range_comp_q33 = ind["range_comp_q33"].values
    range_lb_mean = ind["range_lookback_mean"].values
    rng = ind["range"].values

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    for t in range(n):
        if in_position:
            bars_held += 1
            expansion = (
                not np.isnan(range_lb_mean[t])
                and rng[t] > exp_mult * range_lb_mean[t]
            )
            if bars_held >= hold_bars or expansion:
                exits.iloc[t] = True
                in_position = False
                bars_held = 0
            continue

        if (
            not np.isnan(vol_comp_pctile[t])
            and not np.isnan(range_comp_q33[t])
            and not np.isnan(vol_comp[t])
        ):
            cond = (
                vol_comp_pctile[t] <= pct_comp
                and range_comp[t] <= range_comp_q33[t]
                and volume[t] > vol_comp[t]
                and close[t] > open_[t]
            )
            if cond:
                entries.iloc[t] = True
                in_position = True
                bars_held = 0

    return entries, exits