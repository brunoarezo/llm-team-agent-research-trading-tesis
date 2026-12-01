import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vmult": (1.2, 4.0, "float"),
    "nv": (20, 150, "int"),
    "hold": (6, 18, "int"),
}


def _is_midnight(idx):
    return (idx.hour == 0)


def indicators(df, vmult, nv, hold):
    nv = int(nv)
    hold = int(hold)

    vol_median = df["volume"].rolling(window=nv, min_periods=nv).median().shift(1)
    vol_ratio = df["volume"] / vol_median

    shock = vol_ratio >= vmult
    absorbed_up = df["close"] > df["open"]

    out = pd.DataFrame(index=df.index)
    out["vol_median"] = vol_median
    out["vol_ratio"] = vol_ratio
    out["shock"] = shock.astype(float)
    out["absorbed_up"] = absorbed_up.astype(float)
    out["signal_low"] = df["low"]

    return out


def generate_signals(df, vmult, nv, hold):
    nv = int(nv)
    hold = int(hold)

    idx = df.index
    is_midnight = pd.Series(_is_midnight(idx), index=idx)
    operable = ~is_midnight

    vol_median = df["volume"].rolling(window=nv, min_periods=nv).median().shift(1)
    vol_ratio = df["volume"] / vol_median

    shock = vol_ratio >= vmult
    absorbed_up = df["close"] > df["open"]

    raw_entry = operable & shock & absorbed_up

    n = len(df)
    entries = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    in_position = False
    entry_i = -1
    signal_low = np.nan

    open_arr = df["open"].to_numpy()
    close_arr = df["close"].to_numpy()
    low_arr = df["low"].to_numpy()
    operable_arr = operable.to_numpy()
    raw_entry_arr = raw_entry.to_numpy()

    for i in range(n):
        if not in_position:
            if raw_entry_arr[i]:
                entries.iloc[i] = True
                in_position = True
                entry_i = i
                signal_low = low_arr[i]
            continue

        # en posicion: evaluar condiciones de salida solo en barras operables
        if not operable_arr[i]:
            continue

        bars_held = i - entry_i
        time_exit = bars_held >= hold and (bars_held % hold == 0 or bars_held == hold)
        time_exit = bars_held >= hold
        invalidation_exit = close_arr[i] < signal_low

        if time_exit or invalidation_exit:
            exits.iloc[i] = True
            in_position = False
            entry_i = -1
            signal_low = np.nan

    return entries, exits