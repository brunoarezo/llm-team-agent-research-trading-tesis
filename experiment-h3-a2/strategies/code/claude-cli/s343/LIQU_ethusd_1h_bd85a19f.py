import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_len": (10, 60, "int"),
    "k_sigma": (1.5, 5.0, "float"),
    "frac_recup": (0.3, 0.8, "float"),
    "dd_len": (5, 40, "int"),
    "dd_sigma": (1.5, 5.0, "float"),
}


def indicators(df, vol_len, k_sigma, frac_recup, dd_len, dd_sigma):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ret = close.pct_change()

    # desviacion tipica de retornos de las ultimas vol_len barras, sin mirar la barra actual
    vol = ret.shift(1).rolling(vol_len, min_periods=vol_len).std()

    # umbral de caida desproporcionada para la barra actual
    drop_threshold = k_sigma * vol
    bar_return = ret

    # posicion del cierre dentro del rango de la barra (recuperacion de la mecha)
    bar_range = (high - low).replace(0, np.nan)
    close_pos = (close - low) / bar_range

    # nivel de recuperacion exigido
    recup_level = low + frac_recup * (high - low)

    # maximo de las ultimas dd_len barras, excluyendo la actual (no usa info futura)
    rolling_max = high.shift(1).rolling(dd_len, min_periods=dd_len).max()
    drawdown = (rolling_max - close) / rolling_max

    dd_threshold = dd_sigma * vol

    out = pd.DataFrame(index=df.index)
    out["ret"] = bar_return
    out["vol"] = vol
    out["drop_threshold"] = drop_threshold
    out["close_pos"] = close_pos
    out["recup_level"] = recup_level
    out["rolling_max"] = rolling_max
    out["drawdown"] = drawdown
    out["dd_threshold"] = dd_threshold
    out["bar_mid"] = (high + low) / 2.0
    return out


def generate_signals(df, vol_len, k_sigma, frac_recup, dd_len, dd_sigma):
    ind = indicators(df, vol_len, k_sigma, frac_recup, dd_len, dd_sigma)

    close = df["close"]
    low = df["low"]
    high = df["high"]

    valid = ind["vol"].notna() & ind["rolling_max"].notna() & (df["high"] - df["low"] > 0)

    cond_caida = (ind["ret"] < 0) & (ind["ret"].abs() > ind["drop_threshold"])
    cond_recup = close >= ind["recup_level"]
    cond_purga = ind["drawdown"] > ind["dd_threshold"]

    entries = valid & cond_caida & cond_recup & cond_purga
    entries = entries.fillna(False)

    exits = pd.Series(False, index=df.index)

    hold_max = 48  # limite fijo auxiliar de barras, no es parametro libre
    target_sigma = 0.5  # parte fija del objetivo; combinado con vol del momento de entrada

    in_position = False
    entry_idx = -1
    entry_mid = np.nan
    entry_low = np.nan
    entry_vol = np.nan
    bars_held = 0

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    low_arr = low.to_numpy()
    high_arr = high.to_numpy()
    vol_arr = ind["vol"].to_numpy()
    mid_arr = ind["bar_mid"].to_numpy()

    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if not in_position:
            if entries_arr[i]:
                in_position = True
                entry_idx = i
                entry_mid = mid_arr[i]
                entry_low = low_arr[i]
                entry_vol = vol_arr[i]
                bars_held = 0
        else:
            bars_held += 1
            target_level = entry_mid + target_sigma * entry_vol * entry_mid if not np.isnan(entry_vol) else entry_mid

            hit_target = close_arr[i] >= target_level
            hit_stop = close_arr[i] < entry_low
            hit_time = bars_held >= hold_max

            if hit_target or hit_stop or hit_time:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits