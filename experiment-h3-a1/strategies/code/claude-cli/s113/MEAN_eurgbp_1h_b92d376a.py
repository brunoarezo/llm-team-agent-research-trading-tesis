import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ma_n": (10, 60, "int"),
    "vol_lb": (10, 60, "int"),
    "k_entrada": (0.5, 3.5, "float"),
    "act_max": (0.3, 1.5, "float"),
    "hold_bars": (3, 48, "int"),
}


def indicators(df, ma_n, vol_lb, k_entrada, act_max, hold_bars):
    close = df["close"].astype(float)
    volume = df["volume"].astype(float)

    logret = np.log(close / close.shift(1))

    # sigma_t: desviación típica de los retornos logarítmicos de barra,
    # calculada solo con información hasta t-1 (shift antes del rolling
    # evita usar la barra actual -> sin lookahead).
    sigma_t = logret.shift(1).rolling(window=vol_lb, min_periods=vol_lb).std()

    # media móvil del close (barra cerrada, usa datos hasta t inclusive)
    ma_t = close.rolling(window=ma_n, min_periods=ma_n).mean()

    # desviación normalizada del close respecto a su media móvil
    desv_t = (close - ma_t) / (sigma_t * close)

    # actividad relativa de volumen: volumen actual vs media histórica hasta t-1
    vol_ma_t = volume.shift(1).rolling(window=vol_lb, min_periods=vol_lb).mean()
    vol_rel_t = volume / vol_ma_t

    out = pd.DataFrame(
        {
            "logret": logret,
            "sigma_t": sigma_t,
            "ma_t": ma_t,
            "desv_t": desv_t,
            "vol_ma_t": vol_ma_t,
            "vol_rel_t": vol_rel_t,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_n, vol_lb, k_entrada, act_max, hold_bars):
    ind = indicators(df, ma_n, vol_lb, k_entrada, act_max, hold_bars)

    # .to_numpy(copy=True) evita arrays de solo lectura (vistas internas de
    # pandas/numpy) que provocaban "assignment destination is read-only".
    close = df["close"].to_numpy(dtype=float, copy=True)
    ma_t = ind["ma_t"].to_numpy(dtype=float, copy=True)
    desv_t = ind["desv_t"].to_numpy(dtype=float, copy=True)
    vol_rel_t = ind["vol_rel_t"].to_numpy(dtype=float, copy=True)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    valid = ~(np.isnan(desv_t) | np.isnan(vol_rel_t))
    raw_cond = valid & (desv_t <= -k_entrada) & (vol_rel_t <= act_max)

    in_position = False
    entry_i = -1

    for i in range(n):
        if not in_position:
            if raw_cond[i]:
                entries[i] = True
                in_position = True
                entry_i = i
        else:
            bars_held = i - entry_i
            ma_ok = (not np.isnan(ma_t[i])) and (close[i] >= ma_t[i])
            if ma_ok or bars_held >= hold_bars:
                exits[i] = True
                in_position = False
                entry_i = -1

    entries = pd.Series(entries, index=df.index, name="entries")
    exits = pd.Series(exits, index=df.index, name="exits")
    return entries, exits