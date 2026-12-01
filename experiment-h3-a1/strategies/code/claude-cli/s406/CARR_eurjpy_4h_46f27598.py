import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ma_len": (10, 150, "int"),
    "vol_len": (5, 40, "int"),
    "vol_pct": (20, 70, "float"),
    "hold_bars": (10, 70, "int"),
}


def indicators(df, ma_len, vol_len, vol_pct, hold_bars):
    close = df["close"]

    sma = close.rolling(ma_len, min_periods=ma_len).mean()

    log_ret = np.log(close / close.shift(1))
    realized_vol = log_ret.rolling(vol_len, min_periods=vol_len).std()

    window = 500
    min_hist = max(vol_len * 2, 50)
    vol_percentile_rank = realized_vol.rolling(window, min_periods=min_hist).apply(
        lambda x: pd.Series(x).rank(pct=True).iloc[-1], raw=False
    )

    vol_threshold_low = realized_vol.rolling(window, min_periods=min_hist).quantile(
        vol_pct / 100.0
    )
    vol_threshold_high = realized_vol.rolling(window, min_periods=min_hist).quantile(
        0.85
    )

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["realized_vol"] = realized_vol
    out["vol_percentile_rank"] = vol_percentile_rank
    out["vol_threshold_low"] = vol_threshold_low
    out["vol_threshold_high"] = vol_threshold_high
    out["carry_state"] = (close > sma).astype(float)
    out["calm_regime"] = (realized_vol < vol_threshold_low).astype(float)
    out["liquidation_regime"] = (realized_vol > vol_threshold_high).astype(float)

    return out


def generate_signals(df, ma_len, vol_len, vol_pct, hold_bars):
    close = df["close"]

    sma = close.rolling(ma_len, min_periods=ma_len).mean()

    log_ret = np.log(close / close.shift(1))
    realized_vol = log_ret.rolling(vol_len, min_periods=vol_len).std()

    window = 500
    min_hist = max(vol_len * 2, 50)
    vol_threshold_low = realized_vol.rolling(window, min_periods=min_hist).quantile(
        vol_pct / 100.0
    )
    vol_threshold_high = realized_vol.rolling(window, min_periods=min_hist).quantile(
        0.85
    )

    carry_active = close > sma
    calm_regime = realized_vol < vol_threshold_low
    carry_broken = close < sma
    liquidation_regime = realized_vol > vol_threshold_high

    raw_entry = carry_active & calm_regime
    exit_condition = carry_broken | liquidation_regime

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_since_entry = 0

    valid = sma.notna() & realized_vol.notna() & vol_threshold_low.notna() & vol_threshold_high.notna()

    for i in range(n):
        if not valid.iloc[i]:
            continue

        if in_position:
            bars_since_entry += 1
            time_exit = bars_since_entry >= hold_bars
            cond_exit = bool(exit_condition.iloc[i])
            if time_exit or cond_exit:
                exits.iloc[i] = True
                in_position = False
                bars_since_entry = 0
        else:
            if bool(raw_entry.iloc[i]):
                entries.iloc[i] = True
                in_position = True
                bars_since_entry = 0

    return entries, exits