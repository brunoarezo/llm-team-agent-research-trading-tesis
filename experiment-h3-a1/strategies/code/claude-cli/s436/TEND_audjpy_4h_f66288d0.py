import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_ma": (50, 350, "int"),
    "mom_len": (10, 80, "int"),
    "vol_window": (150, 650, "int"),
    "vol_pctile_max": (50, 100, "float"),
    "exit_low_len": (5, 40, "int"),
}


def indicators(df, trend_ma, mom_len, vol_window, vol_pctile_max, exit_low_len):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_trend = close.rolling(trend_ma).mean()

    mom_ref = close.shift(mom_len)

    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    vol_ratio = atr / close

    vol_window_int = int(vol_window)
    vol_rank = vol_ratio.rolling(vol_window_int).apply(
        lambda x: (x.iloc[:-1] <= x.iloc[-1]).mean() * 100.0 if len(x) > 1 else np.nan,
        raw=False,
    )

    exit_low_len_int = int(exit_low_len)
    rolling_low = low.rolling(exit_low_len_int).min().shift(1)

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["mom_ref"] = mom_ref
    out["atr"] = atr
    out["vol_ratio"] = vol_ratio
    out["vol_rank_pctile"] = vol_rank
    out["rolling_low_exit"] = rolling_low
    return out


def generate_signals(df, trend_ma, mom_len, vol_window, vol_pctile_max, exit_low_len):
    ind = indicators(df, trend_ma, mom_len, vol_window, vol_pctile_max, exit_low_len)
    close = df["close"]

    vol_exit_pctile = min(97.0, max(vol_pctile_max + 5.0, 90.0))

    trend_up = close > ind["sma_trend"]
    momentum_up = close > ind["mom_ref"]
    vol_contained = ind["vol_rank_pctile"] <= vol_pctile_max

    entries = trend_up & momentum_up & vol_contained
    entries = entries.fillna(False)

    exit_trend = close < ind["sma_trend"]
    exit_vol = ind["vol_rank_pctile"] >= vol_exit_pctile
    exit_structural = close < ind["rolling_low_exit"]

    exits = exit_trend | exit_vol | exit_structural
    exits = exits.fillna(False)

    return entries, exits