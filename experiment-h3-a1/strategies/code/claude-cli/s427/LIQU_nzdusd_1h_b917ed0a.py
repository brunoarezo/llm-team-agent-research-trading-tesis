import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "asia_start_hour": (0, 23, "int"),
    "extension_bars": (3, 16, "int"),
    "z_thresh": (1.0, 3.0, "float"),
    "hold_bars": (2, 12, "int"),
}


def indicators(df, asia_start_hour, extension_bars, z_thresh, hold_bars):
    close = df["close"]
    rolling_mean = close.rolling(window=100, min_periods=20).mean()
    rolling_std = close.rolling(window=100, min_periods=20).std()
    safe_std = rolling_std.replace(0, np.nan)
    zscore = (close - rolling_mean) / safe_std

    return pd.DataFrame(
        {
            "zscore": zscore,
            "rolling_mean": rolling_mean,
            "rolling_std": rolling_std,
        },
        index=df.index,
    )


def generate_signals(df, asia_start_hour, extension_bars, z_thresh, hold_bars):
    ind = indicators(df, asia_start_hour, extension_bars, z_thresh, hold_bars)
    zscore = ind["zscore"]
    hours = df.index.hour

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1

    window_active = False
    window_count = 0
    triggered = False

    for i in range(n):
        z = zscore.iloc[i]

        if in_position:
            bars_held = i - entry_idx
            if (not np.isnan(z) and z >= 0.0) or bars_held >= hold_bars:
                exits.iloc[i] = True
                in_position = False
            # mientras hay posicion abierta no se evalua una nueva ventana
            continue

        hour = hours[i]

        # arranca una nueva ventana de extension horaria sin mesas activas
        if hour == asia_start_hour:
            window_active = True
            window_count = 0
            triggered = False

        if window_active:
            window_count += 1

            if not triggered and not np.isnan(z) and z <= -z_thresh:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                triggered = True
                window_active = False

            if window_count >= extension_bars:
                window_active = False

    return entries, exits