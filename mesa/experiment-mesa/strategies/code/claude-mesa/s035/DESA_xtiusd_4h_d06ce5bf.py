import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k_drop": (0.6, 2.2, "float"),
    "vol_max": (0.30, 0.70, "float"),
    "hold_max": (6, 24, "int"),
}

_SMA_STRUCT = 150
_SMA_STRUCT_LAG = 75
_RET_WINDOW = 6
_VOL_WINDOW = 250
_RV_WINDOW = 200
_RV_ANNUALIZER = math.sqrt(1545)
_EXIT_SMA = 8


def indicators(df, k_drop, vol_max, hold_max):
    close = df["close"]

    log_close = np.log(close)
    r6 = log_close - log_close.shift(_RET_WINDOW)
    r1 = log_close.diff()

    # desviación típica autorreferida de r6, ventana de 250 que termina en t-1
    std_r6 = r6.shift(1).rolling(_VOL_WINDOW).std()
    z_drop = -r6 / std_r6.clip(lower=1e-8)

    sma150 = close.rolling(_SMA_STRUCT).mean()
    sma150_lag = sma150.shift(_SMA_STRUCT_LAG)

    rv200 = r1.shift(1).rolling(_RV_WINDOW).std() * _RV_ANNUALIZER

    sma8 = close.rolling(_EXIT_SMA).mean()

    out = pd.DataFrame(index=df.index)
    out["r6"] = r6
    out["std_r6"] = std_r6
    out["z_drop"] = z_drop
    out["sma150"] = sma150
    out["sma150_lag"] = sma150_lag
    out["rv200"] = rv200
    out["sma8"] = sma8
    out["struct_ok"] = (close > sma150) & (sma150 > sma150_lag)
    out["vol_ok"] = rv200 <= vol_max
    out["entry_raw"] = (z_drop >= k_drop) & out["struct_ok"] & out["vol_ok"]

    return out


def generate_signals(df, k_drop, vol_max, hold_max):
    close = df["close"]
    ind = indicators(df, k_drop, vol_max, hold_max)

    entry_raw = ind["entry_raw"].fillna(False)
    sma8 = ind["sma8"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0
    entry_idx = -1

    valid_mask = (
        ind["std_r6"].notna()
        & ind["sma150_lag"].notna()
        & ind["rv200"].notna()
        & ind["sma8"].notna()
    )

    i = 0
    while i < n:
        if not in_position:
            if valid_mask.iloc[i] and entry_raw.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                bars_held = 0
        else:
            bars_held += 1
            rebound = close.iloc[i] > sma8.iloc[i] if not np.isnan(sma8.iloc[i]) else False
            timed_out = bars_held >= hold_max
            if rebound or timed_out:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
        i += 1

    return entries, exits