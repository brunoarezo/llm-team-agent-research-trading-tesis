import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_window": (12, 400, "int"),
    "rank_window": (300, 3500, "int"),
    "vol_pct": (0.2, 0.8, "float"),
    "exit_pct_gap": (0.05, 0.5, "float"),
    "ma_len": (50, 1200, "int"),
}


def indicators(df, vol_window, rank_window, vol_pct, exit_pct_gap, ma_len):
    close = df["close"]

    log_ret = np.log(close / close.shift(1))
    rv = log_ret.rolling(window=vol_window, min_periods=vol_window).std()

    rv_entry_thresh = rv.rolling(window=rank_window, min_periods=vol_window).quantile(vol_pct)

    exit_pct = min(vol_pct + exit_pct_gap, 0.999)
    rv_exit_thresh = rv.rolling(window=rank_window, min_periods=vol_window).quantile(exit_pct)

    sma = close.rolling(window=ma_len, min_periods=ma_len).mean()

    out = pd.DataFrame(index=df.index)
    out["rv"] = rv
    out["rv_entry_thresh"] = rv_entry_thresh
    out["rv_exit_thresh"] = rv_exit_thresh
    out["sma"] = sma
    out["close"] = close
    return out


def generate_signals(df, vol_window, rank_window, vol_pct, exit_pct_gap, ma_len):
    ind = indicators(df, vol_window, rank_window, vol_pct, exit_pct_gap, ma_len)

    rv = ind["rv"]
    rv_entry_thresh = ind["rv_entry_thresh"]
    rv_exit_thresh = ind["rv_exit_thresh"]
    sma = ind["sma"]
    close = ind["close"]

    valid = rv.notna() & rv_entry_thresh.notna() & rv_exit_thresh.notna() & sma.notna()

    cheap_vol = rv <= rv_entry_thresh
    uptrend = close > sma
    entries_raw = cheap_vol & uptrend & valid

    vol_shock = rv > rv_exit_thresh
    downtrend = close < sma
    exits_raw = (vol_shock | downtrend) & valid

    entries = entries_raw & ~entries_raw.shift(1, fill_value=False)
    exits = exits_raw.copy()

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits