import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_vol": (10, 60, "int"),
    "k_ret": (1.0, 4.0, "float"),
    "k_vol": (1.2, 4.0, "float"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, n_vol, k_ret, k_vol, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ret = close.pct_change()
    ret_std = ret.rolling(window=n_vol, min_periods=n_vol).std()
    vol_ma = volume.rolling(window=n_vol, min_periods=n_vol).mean()

    rng = (high - low).replace(0.0, np.nan)
    close_pos = (close - low) / rng
    midpoint = (high + low) / 2.0

    ret_threshold = -k_ret * ret_std
    vol_threshold = k_vol * vol_ma

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["ret_std"] = ret_std
    out["ret_threshold"] = ret_threshold
    out["volume"] = volume
    out["vol_ma"] = vol_ma
    out["vol_threshold"] = vol_threshold
    out["close_pos"] = close_pos
    out["midpoint"] = midpoint
    return out


def generate_signals(df, n_vol, k_ret, k_vol, hold_max):
    ind = indicators(df, n_vol, k_ret, k_vol, hold_max)

    capitulation = (
        (ind["ret"] < ind["ret_threshold"])
        & (ind["volume"] > ind["vol_threshold"])
        & (ind["close_pos"] < 0.25)
    )
    capitulation = capitulation.fillna(False)

    entries = capitulation.shift(1).fillna(False)
    entries = entries.astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    midpoint = ind["midpoint"].to_numpy()
    close_arr = df["close"].to_numpy()
    entries_arr = entries.to_numpy()

    in_position = False
    bars_in_pos = 0
    signal_mid = np.nan

    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            if close_arr[i] > signal_mid or bars_in_pos >= hold_max:
                exits_arr[i] = True
                in_position = False
                signal_mid = np.nan

        if not in_position and entries_arr[i]:
            in_position = True
            bars_in_pos = 0
            # la barra de señal es la barra anterior a la entrada (i-1)
            signal_mid = midpoint[i - 1] if i - 1 >= 0 else np.nan
            if np.isnan(signal_mid):
                # sin punto medio válido, no se puede gestionar la salida
                in_position = False
                entries_arr[i] = False

    entries = pd.Series(entries_arr, index=df.index).astype(bool)
    exits = pd.Series(exits_arr, index=df.index).astype(bool)

    return entries, exits