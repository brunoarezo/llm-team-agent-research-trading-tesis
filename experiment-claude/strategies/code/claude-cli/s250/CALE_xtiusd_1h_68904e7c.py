import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vol_n": (10, 60, "int"),
    "z_ret": (1.0, 4.0, "float"),
    "band_k": (1.0, 4.0, "float"),
    "hold_max": (3, 30, "int"),
    "dow_set": (0, 3, "int"),
}


def _dow_mask(idx, dow_set):
    dow = idx.dayofweek  # lunes=0 ... viernes=4
    dow_set = int(round(dow_set))
    if dow_set == 0:
        activos = {1, 2}          # mar, mie
    elif dow_set == 1:
        activos = {0, 1, 2}       # lun, mar, mie
    elif dow_set == 2:
        activos = {2, 3}          # mie, jue
    else:
        activos = {0, 1, 2, 3, 4} # todos
    return pd.Series(np.isin(dow, list(activos)), index=idx)


def indicators(df, vol_n, z_ret, band_k, hold_max, dow_set):
    vol_n = int(round(vol_n))
    hold_max = int(round(hold_max))

    close = df["close"]
    ret = close.pct_change()

    ret_std = ret.rolling(vol_n, min_periods=vol_n).std()
    ret_mean = ret.rolling(vol_n, min_periods=vol_n).mean()

    ma = close.rolling(vol_n, min_periods=vol_n).mean()
    ma_std = close.rolling(vol_n, min_periods=vol_n).std()
    lower_band = ma - band_k * ma_std

    ret_z = (ret - ret_mean) / ret_std.replace(0.0, np.nan)

    dow_active = _dow_mask(df.index, dow_set)

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["ret_z"] = ret_z
    out["ma"] = ma
    out["lower_band"] = lower_band
    out["dow_active"] = dow_active
    return out


def generate_signals(df, vol_n, z_ret, band_k, hold_max, dow_set):
    vol_n = int(round(vol_n))
    hold_max = int(round(hold_max))

    ind = indicators(df, vol_n, z_ret, band_k, hold_max, dow_set)
    close = df["close"]

    extreme_drop = ind["ret_z"] < -float(z_ret)
    below_band = close < ind["lower_band"]
    dow_active = ind["dow_active"]

    raw_signal = extreme_drop & below_band & dow_active
    raw_signal = raw_signal.fillna(False)

    # Entrada en la apertura de la barra siguiente: la señal calculada con la
    # barra cerrada se traslada una posición hacia adelante.
    entries = raw_signal.shift(1).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_i = -1
    for i in range(n):
        if in_position:
            crossed_back = close.iloc[i] >= ind["ma"].iloc[i] if not pd.isna(ind["ma"].iloc[i]) else False
            bars_held = i - entry_i
            if crossed_back or bars_held >= hold_max:
                exits.iloc[i] = True
                in_position = False
                continue
        if (not in_position) and bool(entries.iloc[i]):
            in_position = True
            entry_i = i

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits