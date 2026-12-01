import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_lookback": (10, 30, "int"),
    "vol_pctile": (60, 80, "int"),
    "drop_atr": (1.0, 2.0, "float"),
    "hold_bars": (6, 24, "int"),
}


def _atr(df, period=14):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(period, min_periods=period).mean()


def _realized_vol_percentile(df, vol_lookback, window=500):
    log_ret = np.log(df["close"] / df["close"].shift(1))
    realized_vol = log_ret.rolling(vol_lookback, min_periods=vol_lookback).std()

    def pct_rank_last(x):
        if np.isnan(x[-1]):
            return np.nan
        valid = x[~np.isnan(x)]
        if len(valid) == 0:
            return np.nan
        return 100.0 * (valid < x[-1]).sum() / len(valid)

    pctile = realized_vol.rolling(window, min_periods=max(10, vol_lookback)).apply(
        pct_rank_last, raw=True
    )
    return realized_vol, pctile


def indicators(df, vol_lookback, vol_pctile, drop_atr, hold_bars):
    atr = _atr(df, 14)
    realized_vol, vol_pctile_series = _realized_vol_percentile(df, vol_lookback)

    close_5_ago = df["close"].shift(5)
    drop_amount = close_5_ago - df["close"]
    drop_threshold = drop_atr * atr

    range_mid = (df["high"] + df["low"]) / 2.0
    above_mid = df["close"] > range_mid

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["realized_vol"] = realized_vol
    out["vol_pctile"] = vol_pctile_series
    out["drop_amount"] = drop_amount
    out["drop_threshold"] = drop_threshold
    out["range_mid"] = range_mid
    out["above_mid"] = above_mid.astype(float)
    return out


def generate_signals(df, vol_lookback, vol_pctile, drop_atr, hold_bars):
    ind = indicators(df, vol_lookback, vol_pctile, drop_atr, hold_bars)

    vol_high = ind["vol_pctile"] > vol_pctile
    dropped = ind["drop_amount"] >= ind["drop_threshold"]
    above_mid = ind["above_mid"] > 0.5

    raw_entry = vol_high & dropped & above_mid
    raw_entry = raw_entry.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].values
    atr_vals = ind["atr"].values
    vol_pctile_vals = ind["vol_pctile"].values
    drop_atr_val = drop_atr

    in_position = False
    entry_idx = -1
    entry_price = np.nan

    for i in range(n):
        if not in_position:
            if bool(raw_entry.iloc[i]):
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_price = close[i]
        else:
            bars_since_entry = i - entry_idx
            cond_hold = bars_since_entry >= hold_bars

            vp = vol_pctile_vals[i]
            cond_vol_normal = (not np.isnan(vp)) and (vp < 50)

            atr_now = atr_vals[i]
            cond_cascade = (not np.isnan(atr_now)) and (
                close[i] <= entry_price - drop_atr_val * atr_now
            )

            if cond_hold or cond_vol_normal or cond_cascade:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan

    return entries, exits