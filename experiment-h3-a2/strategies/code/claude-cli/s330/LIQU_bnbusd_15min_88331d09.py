import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_len": (10, 60, "int"),
    "drop_sigma": (1.5, 4.0, "float"),
    "tick_q": (0.6, 0.95, "float"),
    "hold_bars": (5, 60, "int"),
}


def indicators(df, vol_len, drop_sigma, tick_q, hold_bars):
    close = df["close"]
    volume = df["volume"]

    ret = close / close.shift(1) - 1
    rolling_std = ret.rolling(vol_len, min_periods=vol_len).std()
    vol_threshold = -drop_sigma * rolling_std

    rolling_vol_q = volume.rolling(vol_len, min_periods=vol_len).quantile(tick_q)

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["rolling_std"] = rolling_std
    out["drop_threshold"] = vol_threshold
    out["volume"] = volume
    out["volume_quantile_threshold"] = rolling_vol_q
    out["crash_bar"] = (ret <= vol_threshold) & (volume >= rolling_vol_q)
    return out


def generate_signals(df, vol_len, drop_sigma, tick_q, hold_bars):
    close = df["close"]
    volume = df["volume"]

    ret = close / close.shift(1) - 1
    rolling_std = ret.rolling(vol_len, min_periods=vol_len).std()
    vol_threshold = -drop_sigma * rolling_std
    rolling_vol_q = volume.rolling(vol_len, min_periods=vol_len).quantile(tick_q)

    crash_bar = (ret <= vol_threshold) & (volume >= rolling_vol_q)
    crash_bar = crash_bar.fillna(False)

    # close previo a la barra de desplome (recuperación completa del hueco)
    pre_crash_close = close.shift(1)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    target_price = np.nan

    crash_arr = crash_bar.to_numpy()
    close_arr = close.to_numpy()
    pre_crash_arr = pre_crash_close.to_numpy()

    for i in range(n):
        if not in_position:
            # señal detectada en la barra i (cerrada); se entra en la apertura de i+1
            if crash_arr[i] and i + 1 < n:
                entries.iloc[i + 1] = True
                in_position = True
                entry_idx = i + 1
                target_price = pre_crash_arr[i]
            continue
        else:
            bars_held = i - entry_idx
            recovered = close_arr[i] >= target_price if not np.isnan(target_price) else False
            timed_out = bars_held >= hold_bars
            if recovered or timed_out:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                target_price = np.nan

    return entries, exits