import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "trend_len": (18, 120, "int"),
    "var_len": (8, 60, "int"),
    "exit_q": (0.5, 0.92, "float"),
    "reentry_q": (0.15, 0.65, "float"),
}


def indicators(df, trend_len, var_len, exit_q, reentry_q):
    close = df["close"]

    trend_ma = close.shift(1).rolling(window=trend_len, min_periods=trend_len).mean()

    log_ret = np.log(close / close.shift(1))
    realized_var = log_ret.rolling(window=var_len, min_periods=var_len).var()

    q_window = 500
    q_t = realized_var.rolling(window=q_window, min_periods=max(var_len, 20)).rank(pct=True)

    out = pd.DataFrame(index=df.index)
    out["trend_ma"] = trend_ma
    out["realized_var"] = realized_var
    out["q_t"] = q_t
    out["above_trend"] = close > trend_ma

    return out


def generate_signals(df, trend_len, var_len, exit_q, reentry_q):
    ind = indicators(df, trend_len, var_len, exit_q, reentry_q)

    above_trend = ind["above_trend"]
    q_t = ind["q_t"]

    valid = above_trend.notna() & q_t.notna()

    entries = (above_trend & (q_t <= reentry_q)) & valid
    exits = ((q_t >= exit_q) | (~above_trend)) & valid

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits