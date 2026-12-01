import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_trend": (3, 30, "int"),
    "vr_max": (0.3, 0.65, "float"),
    "hold_max": (12, 60, "int"),
}

V_SHORT = 10
V_LONG = 90
VR_EXIT = 1.0


def indicators(df, n_trend, vr_max, hold_max):
    close = df["close"]
    r = np.log(close / close.shift(1))

    v_c = r.rolling(V_SHORT).std()
    v_l = r.rolling(V_LONG).std()
    vr = v_c / v_l

    mom = close - close.shift(n_trend)

    hour = df.index.hour
    valid_hour = pd.Series(hour != 0, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["r"] = r
    out["v_c"] = v_c
    out["v_l"] = v_l
    out["vr"] = vr
    out["momentum"] = mom
    out["valid_hour"] = valid_hour

    return out


def generate_signals(df, n_trend, vr_max, hold_max):
    close = df["close"]
    ind = indicators(df, n_trend, vr_max, hold_max)

    vr = ind["vr"]
    valid_hour = ind["valid_hour"]

    close_shifted = close.shift(n_trend)
    trend_up = close > close_shifted
    trend_down = close < close_shifted

    compression_ok = vr <= vr_max
    compression_broken = vr > VR_EXIT

    raw_entry = trend_up & compression_ok & valid_hour
    raw_exit_signal = (trend_down | compression_broken) & valid_hour

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    re_arr = raw_entry.to_numpy()
    rex_arr = raw_exit_signal.to_numpy()
    vh_arr = valid_hour.to_numpy()

    in_position = False
    bars_held = 0

    for t in range(n):
        if not in_position:
            if re_arr[t]:
                entries[t] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            exit_now = False
            if vh_arr[t] and rex_arr[t]:
                exit_now = True
            elif bars_held >= hold_max:
                exit_now = True

            if exit_now:
                exits[t] = True
                in_position = False
                bars_held = 0
                # permitir reentrada en la misma barra de salida si vuelve a cumplirse
                if vh_arr[t] and re_arr[t]:
                    entries[t] = True
                    in_position = True
                    bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits