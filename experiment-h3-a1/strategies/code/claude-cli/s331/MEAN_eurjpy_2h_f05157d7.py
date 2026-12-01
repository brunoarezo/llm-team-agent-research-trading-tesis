import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_len": (10, 40, "int"),
    "regime_ma": (30, 100, "int"),
    "z_entry": (1.5, 3.0, "float"),
    "z_stop": (2.5, 5.0, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, ma_len, regime_ma, z_entry, z_stop, hold_max):
    close = df["close"]

    sma = close.rolling(ma_len).mean()
    std = close.rolling(ma_len).std()
    z = (close - sma) / std.replace(0.0, np.nan)

    sma_regime = close.rolling(regime_ma).mean()
    carry_up = sma > sma_regime

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["std"] = std
    out["z"] = z
    out["sma_regime"] = sma_regime
    out["carry_up"] = carry_up.astype(float)

    return out


def generate_signals(df, ma_len, regime_ma, z_entry, z_stop, hold_max):
    ind = indicators(df, ma_len, regime_ma, z_entry, z_stop, hold_max)
    z = ind["z"]
    carry_up = ind["carry_up"] == 1.0

    z_prev = z.shift(1)

    z_exit = 0.0

    entry_trigger = (z < -z_entry) & (z_prev >= -z_entry) & carry_up
    entry_trigger = entry_trigger.fillna(False)

    valid = z.notna()

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_pos = False
    bars_in_pos = 0

    entry_vals = entry_trigger.to_numpy()
    z_vals = z.to_numpy()
    valid_vals = valid.to_numpy()

    entries_arr = np.zeros(len(df), dtype=bool)
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if not valid_vals[i]:
            if in_pos:
                bars_in_pos += 1
            continue

        if in_pos:
            bars_in_pos += 1
            zi = z_vals[i]
            if zi < -z_stop:
                exits_arr[i] = True
                in_pos = False
                bars_in_pos = 0
            elif zi > -z_exit:
                exits_arr[i] = True
                in_pos = False
                bars_in_pos = 0
            elif bars_in_pos >= hold_max:
                exits_arr[i] = True
                in_pos = False
                bars_in_pos = 0
        else:
            if entry_vals[i]:
                entries_arr[i] = True
                in_pos = True
                bars_in_pos = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits