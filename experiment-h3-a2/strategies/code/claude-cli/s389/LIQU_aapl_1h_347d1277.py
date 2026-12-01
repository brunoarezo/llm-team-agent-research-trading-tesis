import numpy as np
import pandas as pd

PARAM_SPACE = {
    "vol_win": (10, 60, "int"),
    "k_sd": (1.0, 4.0, "float"),
    "lower_third": (0.15, 0.5, "float"),
    "hold_max": (2, 20, "int"),
}


def indicators(df, vol_win, k_sd, lower_third, hold_max):
    eps = 1e-12
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ret = np.log(close / close.shift(1))
    sd = ret.rolling(vol_win, min_periods=vol_win).std().shift(1)

    rng = (high - low) + eps
    close_pos = (close - low) / rng

    vol_mean = volume.rolling(vol_win, min_periods=vol_win).mean()

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["sd"] = sd
    out["close_pos"] = close_pos
    out["vol_mean"] = vol_mean
    out["drop_thresh"] = -k_sd * sd
    return out


def generate_signals(df, vol_win, k_sd, lower_third, hold_max):
    eps = 1e-12
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]
    idx = df.index

    ind = indicators(df, vol_win, k_sd, lower_third, hold_max)
    ret = ind["ret"]
    sd = ind["sd"]
    close_pos = ind["close_pos"]
    vol_mean = ind["vol_mean"]

    ret_prev = ret.shift(1)
    sd_prev = sd.shift(1)
    close_pos_prev = close_pos.shift(1)
    close_prev = close.shift(1)
    high_prev = high.shift(1)
    low_prev = low.shift(1)
    volume_prev = volume.shift(1)
    vol_mean_prev = vol_mean.shift(1)

    cond_drop = ret_prev <= (-k_sd * sd_prev)
    cond_lower_third = close_pos_prev < lower_third
    cond_reabsorb = close > close_prev
    cond_volume = volume_prev > vol_mean_prev

    entries = (cond_drop & cond_lower_third & cond_reabsorb & cond_volume).fillna(False)

    # Identificar el final de cada sesión (cambio de día) para forzar salida intradía
    day = pd.Series(idx.date, index=idx)
    is_session_end = (day != day.shift(-1)).fillna(True)

    n = len(idx)
    exits = pd.Series(False, index=idx)

    entry_positions = np.flatnonzero(entries.to_numpy())
    high_prev_arr = high_prev.to_numpy()
    low_arr = low.to_numpy()
    close_arr = close.to_numpy()
    session_end_arr = is_session_end.to_numpy()

    for pos in entry_positions:
        drop_high = high_prev_arr[pos]  # high de la barra del desplome (t-1)
        drop_low = low_arr[pos]  # low de la barra t (de entrada), usado como stop
        exit_pos = None
        max_pos = min(pos + hold_max, n - 1)
        for j in range(pos + 1, n):
            if close_arr[j] >= drop_high:
                exit_pos = j
                break
            if close_arr[j] < drop_low:
                exit_pos = j
                break
            if j >= max_pos:
                exit_pos = j
                break
            if session_end_arr[j]:
                exit_pos = j
                break
        if exit_pos is None:
            exit_pos = n - 1
        exits.iloc[exit_pos] = True

    return entries, exits