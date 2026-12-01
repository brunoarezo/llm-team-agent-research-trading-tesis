import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_len": (20, 60, "int"),
    "vol_pct": (0.6, 0.9, "float"),
    "exit_ma": (8, 16, "int"),
}

VOL_WINDOW = 30
VOL_LOOKBACK = 500
STOP_LOSS_PCT = 0.12


def indicators(df, ma_len, vol_pct, exit_ma):
    close = df["close"]

    sma_entry = close.rolling(ma_len).mean()
    sma_exit = close.rolling(exit_ma).mean()

    log_ret = np.log(close / close.shift(1))
    realized_vol = log_ret.rolling(VOL_WINDOW).std()

    vol_threshold = realized_vol.rolling(VOL_LOOKBACK).quantile(vol_pct)

    out = pd.DataFrame(index=df.index)
    out["sma_entry"] = sma_entry
    out["sma_exit"] = sma_exit
    out["realized_vol"] = realized_vol
    out["vol_threshold"] = vol_threshold
    return out


def generate_signals(df, ma_len, vol_pct, exit_ma):
    close = df["close"]
    ind = indicators(df, ma_len, vol_pct, exit_ma)

    trend_ok = close > ind["sma_entry"]
    vol_ok = ind["realized_vol"] < ind["vol_threshold"]

    raw_entry = (trend_ok & vol_ok).fillna(False)
    raw_exit_trend = (close < ind["sma_exit"]).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = None

    idx = df.index
    for i in range(len(idx)):
        if i == 0:
            continue

        if not in_position:
            if raw_entry.iloc[i - 1]:
                entries.iloc[i] = True
                in_position = True
                entry_price = df["open"].iloc[i]
        else:
            stop_hit = False
            if entry_price is not None:
                current_close = close.iloc[i - 1]
                if current_close <= entry_price * (1 - STOP_LOSS_PCT):
                    stop_hit = True

            if raw_exit_trend.iloc[i - 1] or stop_hit:
                exits.iloc[i] = True
                in_position = False
                entry_price = None

    return entries, exits