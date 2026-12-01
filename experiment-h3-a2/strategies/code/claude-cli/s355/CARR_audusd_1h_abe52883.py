import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_len": (20, 100, "int"),
    "vol_len": (10, 40, "int"),
    "vol_pct": (0.3, 0.8, "float"),
    "pull_len": (5, 30, "int"),
    "hold_max": (20, 150, "int"),
}


def indicators(df, ma_len, vol_len, vol_pct, pull_len, hold_max):
    close = df["close"]

    ma = close.rolling(ma_len).mean()

    log_ret = np.log(close / close.shift(1))
    vol = log_ret.rolling(vol_len).std()

    vol_threshold = vol.rolling(500, min_periods=vol_len).quantile(vol_pct)

    pull_high = close.rolling(pull_len).max()

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["vol"] = vol
    out["vol_threshold"] = vol_threshold
    out["pull_high"] = pull_high
    out["close"] = close
    return out


def generate_signals(df, ma_len, vol_len, vol_pct, pull_len, hold_max):
    close = df["close"]

    ma = close.rolling(ma_len).mean()

    log_ret = np.log(close / close.shift(1))
    vol = log_ret.rolling(vol_len).std()
    vol_threshold = vol.rolling(500, min_periods=vol_len).quantile(vol_pct)

    pull_high = close.rolling(pull_len).max()
    close_pull_ago = close.shift(pull_len)

    # Usar datos cerrados hasta la barra anterior (shift(1))
    close_prev = close.shift(1)
    ma_prev = ma.shift(1)
    vol_prev = vol.shift(1)
    vol_threshold_prev = vol_threshold.shift(1)
    close_pull_ago_prev = close_pull_ago.shift(1)

    regime_vivo = close_prev > ma_prev
    vol_contenida = vol_prev < vol_threshold_prev
    retroceso_superficial = (close_prev < close_pull_ago_prev) & (close_prev > ma_prev)

    entries = regime_vivo & vol_contenida & retroceso_superficial
    entries = entries.fillna(False)

    carry_cobrado = close > pull_high.shift(1)
    regimen_roto = close < ma

    exits_signal = (carry_cobrado | regimen_roto).fillna(False)

    # Salida por tiempo máximo en posición, procesada barra a barra
    entries_arr = entries.to_numpy()
    exits_signal_arr = exits_signal.to_numpy()
    n = len(df)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            if exits_signal_arr[i] or bars_held >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_held = 0

        if not in_position and entries_arr[i]:
            in_position = True
            bars_held = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits