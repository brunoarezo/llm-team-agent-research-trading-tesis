import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_period": (60, 200, "int"),
    "mom_period": (10, 40, "int"),
    "mom_pct_lookback": (125, 750, "int"),
    "mom_pct_cap": (60.0, 95.0, "float"),
    "atr_period": (10, 30, "int"),
    "atr_median_lookback": (125, 500, "int"),
    "atr_exit_mult": (1.3, 2.2, "float"),
}


def _atr(df, period):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(period, min_periods=period).mean()


def indicators(
    df,
    ma_period,
    mom_period,
    mom_pct_lookback,
    mom_pct_cap,
    atr_period,
    atr_median_lookback,
    atr_exit_mult,
):
    close = df["close"]

    ma = close.rolling(ma_period, min_periods=ma_period).mean()

    mom = close.pct_change(mom_period)

    # percentil histórico (causal) del retorno acumulado de mom_period barras,
    # calculado únicamente con datos hasta la barra actual (rolling rank).
    mom_pctile = mom.rolling(mom_pct_lookback, min_periods=mom_pct_lookback).rank(pct=True) * 100.0

    atr = _atr(df, atr_period)
    atr_median = atr.rolling(atr_median_lookback, min_periods=atr_median_lookback).median()
    atr_ratio = atr / atr_median

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["mom"] = mom
    out["mom_pctile"] = mom_pctile
    out["atr"] = atr
    out["atr_median"] = atr_median
    out["atr_ratio"] = atr_ratio
    return out


def generate_signals(
    df,
    ma_period,
    mom_period,
    mom_pct_lookback,
    mom_pct_cap,
    atr_period,
    atr_median_lookback,
    atr_exit_mult,
):
    ind = indicators(
        df,
        ma_period,
        mom_period,
        mom_pct_lookback,
        mom_pct_cap,
        atr_period,
        atr_median_lookback,
        atr_exit_mult,
    )

    close = df["close"]

    above_ma = close > ind["ma"]
    mom_positive = ind["mom"] > 0
    mom_not_extreme = ind["mom_pctile"] < mom_pct_cap
    vol_calm = ind["atr_ratio"] < 1.0

    entries = above_ma & mom_positive & mom_not_extreme & vol_calm
    entries = entries.fillna(False)

    vol_spike = ind["atr_ratio"] > atr_exit_mult
    below_ma = close < ind["ma"]

    exits = vol_spike | below_ma
    exits = exits.fillna(False)

    return entries, exits