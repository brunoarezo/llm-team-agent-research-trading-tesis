import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_window": (10, 120, "int"),
    "caida_sigma": (1.0, 3.5, "float"),
    "vol_mult": (1.1, 2.5, "float"),
    "hold_bars": (1, 8, "int"),
}


def indicators(df, vol_window, caida_sigma, vol_mult, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ret = close / close.shift(1) - 1
    sigma = ret.rolling(vol_window).std().shift(1)
    vol_avg = volume.rolling(vol_window).mean().shift(1)

    rng = (high - low).replace(0, np.nan)
    close_pos = (close - low) / rng

    drop_threshold = -caida_sigma * sigma
    vol_ratio = volume / vol_avg

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["sigma"] = sigma
    out["drop_threshold"] = drop_threshold
    out["vol_ratio"] = vol_ratio
    out["vol_mult_level"] = vol_mult
    out["close_pos"] = close_pos
    return out


def generate_signals(df, vol_window, caida_sigma, vol_mult, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]
    n = len(df)

    ret = close / close.shift(1) - 1
    sigma = ret.rolling(vol_window).std().shift(1)
    vol_avg = volume.rolling(vol_window).mean().shift(1)

    rng = (high - low).replace(0, np.nan)
    close_pos = (close - low) / rng

    cond_drop = ret < (-caida_sigma * sigma)
    cond_vol = volume > (vol_mult * vol_avg)
    cond_close_low = close_pos < 0.33

    raw_entry = (cond_drop & cond_vol & cond_close_low).fillna(False)

    # Detectar cambio de sesión (día distinto) para evitar arrastrar overnight
    dates = pd.Series(df.index.date, index=df.index)
    is_last_bar_of_session = dates != dates.shift(-1)
    is_last_bar_of_session.iloc[-1] = True

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_bar_high = np.nan

    raw_entry_arr = raw_entry.values
    is_last_arr = is_last_bar_of_session.values
    close_arr = close.values
    high_arr = high.values
    dates_arr = dates.values

    for i in range(n):
        if not in_position:
            if raw_entry_arr[i] and not is_last_arr[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_bar_high = high_arr[i]
        else:
            bars_held = i - entry_idx
            same_session = dates_arr[i] == dates_arr[entry_idx]

            exit_now = False
            # (a) recuperacion de la concesion: cierre supera el maximo de la barra de entrada
            if close_arr[i] > entry_bar_high:
                exit_now = True
            # (b) han pasado hold_bars barras desde la entrada
            if bars_held >= hold_bars:
                exit_now = True
            # (c) ultima barra de la sesion antes de que hold_bars exceda el cierre (evitar overnight)
            if same_session and is_last_arr[i]:
                exit_now = True
            if not same_session:
                # ya cruzamos a otra sesion sin haber salido antes: forzar salida inmediata
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_bar_high = np.nan

    return entries, exits