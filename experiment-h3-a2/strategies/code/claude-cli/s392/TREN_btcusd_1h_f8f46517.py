import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "donchian_n": (10, 150, "int"),
    "sma_n": (50, 350, "int"),
    "vol_n": (6, 60, "int"),
    "vol_pct": (50.0, 97.0, "float"),
    "salida_n": (6, 60, "int"),
}


def indicators(df, donchian_n, sma_n, vol_n, vol_pct, salida_n):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    donchian_high = high.rolling(donchian_n).max().shift(1)
    donchian_low_exit = low.rolling(salida_n).min().shift(1)

    sma = close.rolling(sma_n).mean()

    log_ret = np.log(close / close.shift(1))
    realized_vol = log_ret.rolling(vol_n).std()

    vol_rank_pct = realized_vol.rolling(500, min_periods=vol_n).apply(
        lambda x: pd.Series(x).rank(pct=True).iloc[-1], raw=False
    ) * 100.0

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low_exit"] = donchian_low_exit
    out["sma"] = sma
    out["realized_vol"] = realized_vol
    out["vol_rank_pct"] = vol_rank_pct
    return out


def generate_signals(df, donchian_n, sma_n, vol_n, vol_pct, salida_n):
    ind = indicators(df, donchian_n, sma_n, vol_n, vol_pct, salida_n)
    close = df["close"]

    breakout_up = close > ind["donchian_high"]
    trend_up = close > ind["sma"]
    vol_ok = ind["vol_rank_pct"] < vol_pct

    entries = breakout_up & trend_up & vol_ok
    entries = entries.fillna(False)

    breakout_down = close < ind["donchian_low_exit"]
    trend_lost = close < ind["sma"]

    exits = breakout_down | trend_lost
    exits = exits.fillna(False)

    return entries, exits