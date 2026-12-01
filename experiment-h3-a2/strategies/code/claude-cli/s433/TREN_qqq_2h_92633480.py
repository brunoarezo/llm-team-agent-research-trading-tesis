import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_len": (10, 150, "int"),
    "var_len": (5, 40, "int"),
    "var_q": (0.3, 0.75, "float"),
    "exit_q": (0.55, 0.95, "float"),
    "stop_bars": (1, 5, "int"),
}


def indicators(df, ma_len, var_len, var_q, exit_q, stop_bars):
    close = df["close"]

    sma = close.rolling(ma_len, min_periods=ma_len).mean()

    log_ret = np.log(close / close.shift(1))
    realized_vol = log_ret.rolling(var_len, min_periods=var_len).std()

    roll_window = 500
    min_hist = max(var_len * 2, 30)

    def rolling_quantile(series, q):
        return series.rolling(roll_window, min_periods=min_hist).quantile(q)

    entry_thresh = rolling_quantile(realized_vol, var_q)
    exit_thresh = rolling_quantile(realized_vol, exit_q)

    above_ma = close > sma
    below_ma = close < sma
    below_ma_streak = below_ma.astype(int).groupby(
        (~below_ma).cumsum()
    ).cumsum()

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["realized_vol"] = realized_vol
    out["entry_thresh"] = entry_thresh
    out["exit_thresh"] = exit_thresh
    out["above_ma"] = above_ma
    out["below_ma_streak"] = below_ma_streak
    return out


def generate_signals(df, ma_len, var_len, var_q, exit_q, stop_bars):
    ind = indicators(df, ma_len, var_len, var_q, exit_q, stop_bars)

    trend_ok = ind["above_ma"].fillna(False)
    vol_quiet = ind["realized_vol"] < ind["entry_thresh"]
    vol_quiet = vol_quiet.fillna(False)

    entry_cond = trend_ok & vol_quiet

    vol_spike = ind["realized_vol"] > ind["exit_thresh"]
    vol_spike = vol_spike.fillna(False)

    trend_broken = ind["below_ma_streak"] >= stop_bars

    exit_cond = vol_spike | trend_broken

    valid = ind["entry_thresh"].notna() & ind["exit_thresh"].notna() & ind["sma"].notna()
    entry_cond = entry_cond & valid
    exit_cond = exit_cond & valid

    entries = entry_cond.shift(1).fillna(False).astype(bool)
    exits = exit_cond.shift(1).fillna(False).astype(bool)

    entries = entries & ~exits

    return entries, exits