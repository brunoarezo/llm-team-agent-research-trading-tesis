import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_ma": (10, 60, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_act": (0.4, 1.0, "float"),
    "salida_z": (0.0, 1.0, "float"),
    "max_bars": (5, 60, "int"),
}


def indicators(df, n_ma, umbral_z, umbral_act, salida_z, max_bars):
    close = df["close"]
    volume = df["volume"]
    high = df["high"]
    low = df["low"]

    ma = close.rolling(n_ma, min_periods=n_ma).mean()
    sd = close.rolling(n_ma, min_periods=n_ma).std()
    z = (close - ma) / sd.replace(0.0, np.nan)

    vol_ma = volume.rolling(n_ma, min_periods=n_ma).mean()
    act = volume / vol_ma.replace(0.0, np.nan)

    rng = (high - low).replace(0.0, np.nan)
    close_pos = (close - low) / rng

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["sd"] = sd
    out["z"] = z
    out["act"] = act
    out["close_pos"] = close_pos
    return out


def generate_signals(df, n_ma, umbral_z, umbral_act, salida_z, max_bars):
    ind = indicators(df, n_ma, umbral_z, umbral_act, salida_z, max_bars)
    z = ind["z"]
    act = ind["act"]
    close_pos = ind["close_pos"]

    valid = z.notna() & act.notna() & close_pos.notna()

    raw_entry = (
        (z < -umbral_z)
        & (act < umbral_act)
        & (close_pos > 0.5)
        & valid
    )

    stop_loss = z < -3.0 * umbral_z

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0

    z_vals = z.values
    stop_vals = stop_loss.values
    raw_vals = raw_entry.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            zi = z_vals[i]
            exit_condition = (
                (not np.isnan(zi) and zi >= -salida_z)
                or bool(stop_vals[i])
                or (bars_in_pos >= max_bars)
            )
            if exit_condition:
                exits_arr[i] = True
                in_position = False
                bars_in_pos = 0
        else:
            if raw_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_pos = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits