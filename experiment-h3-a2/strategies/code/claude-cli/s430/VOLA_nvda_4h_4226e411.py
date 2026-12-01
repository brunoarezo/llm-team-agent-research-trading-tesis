import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_window": (6, 80, "int"),
    "rank_window": (120, 900, "int"),
    "entry_q": (0.3, 0.6, "float"),
    "exit_q": (0.7, 0.9, "float"),
    "trend_len": (40, 200, "int"),
}


def indicators(df, vol_window, rank_window, entry_q, exit_q, trend_len):
    close = df["close"]

    log_ret = np.log(close / close.shift(1))
    realized_var = (log_ret ** 2).rolling(window=vol_window, min_periods=vol_window).sum()

    # Usar solo datos hasta la barra anterior para el ranking (evita look-ahead)
    realized_var_lag = realized_var.shift(1)

    entry_threshold = realized_var_lag.rolling(
        window=rank_window, min_periods=rank_window
    ).quantile(entry_q)

    exit_threshold = realized_var_lag.rolling(
        window=rank_window, min_periods=rank_window
    ).quantile(exit_q)

    trend_ma = close.rolling(window=trend_len, min_periods=trend_len).mean()

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["realized_var"] = realized_var
    out["realized_var_lag"] = realized_var_lag
    out["entry_threshold"] = entry_threshold
    out["exit_threshold"] = exit_threshold
    out["trend_ma"] = trend_ma
    out["close"] = close

    return out


def generate_signals(df, vol_window, rank_window, entry_q, exit_q, trend_len):
    ind = indicators(df, vol_window, rank_window, entry_q, exit_q, trend_len)

    close = ind["close"]
    realized_var_lag = ind["realized_var_lag"]
    entry_threshold = ind["entry_threshold"]
    exit_threshold = ind["exit_threshold"]
    trend_ma = ind["trend_ma"]

    low_var = realized_var_lag < entry_threshold
    above_trend = close > trend_ma

    entries = (low_var & above_trend).fillna(False)

    high_var = realized_var_lag > exit_threshold
    below_trend = close < trend_ma

    exits = (high_var | below_trend).fillna(False)

    valid = entry_threshold.notna() & exit_threshold.notna() & trend_ma.notna()
    entries = entries & valid
    exits = exits & valid

    return entries, exits