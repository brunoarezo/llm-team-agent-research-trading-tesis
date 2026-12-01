import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_vol": (8, 40, "int"),
    "k_vol": (0.5, 1.3, "float"),
    "n_tend": (20, 120, "int"),
    "hora_entrada": (0, 6, "int"),
    "hold_bars": (4, 20, "int"),
}


def indicators(df, n_vol, k_vol, n_tend, hora_entrada, hold_bars):
    close = df["close"]

    log_ret = np.log(close / close.shift(1))
    vol_realizada = log_ret.rolling(window=n_vol, min_periods=n_vol).std()
    vol_mediana = vol_realizada.rolling(window=250, min_periods=n_vol).median()

    sma_tend = close.rolling(window=n_tend, min_periods=n_tend).mean()

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["vol_realizada"] = vol_realizada
    out["vol_mediana"] = vol_mediana
    out["sma_tend"] = sma_tend
    out["vol_ratio"] = vol_realizada / vol_mediana
    return out


def generate_signals(df, n_vol, k_vol, n_tend, hora_entrada, hold_bars):
    ind = indicators(df, n_vol, k_vol, n_tend, hora_entrada, hold_bars)

    close = df["close"]
    vol_realizada = ind["vol_realizada"]
    vol_mediana = ind["vol_mediana"]
    sma_tend = ind["sma_tend"]

    valid = vol_realizada.notna() & vol_mediana.notna() & sma_tend.notna()

    vol_estable = vol_realizada < (k_vol * vol_mediana)
    tendencia_favorable = close > sma_tend
    hora_ok = df.index.hour == hora_entrada

    entries = valid & hora_ok & vol_estable & tendencia_favorable

    desapalancamiento = valid & (vol_realizada > (2 * k_vol * vol_mediana))

    entries = entries.fillna(False)
    desapalancamiento = desapalancamiento.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_positions = np.flatnonzero(entries.to_numpy())
    deleverage_arr = desapalancamiento.to_numpy()

    in_position = False
    position_end_idx = -1

    exits_arr = np.zeros(n, dtype=bool)
    entries_arr = entries.to_numpy().copy()

    for i in range(n):
        if in_position:
            # revisar salida por desapalancamiento en esta barra cerrada
            if deleverage_arr[i]:
                exits_arr[i] = True
                in_position = False
                continue
            if i >= position_end_idx:
                exits_arr[i] = True
                in_position = False
                continue
            # ya en posición: no permitir nueva entrada simultánea
            entries_arr[i] = False
        else:
            if entries_arr[i]:
                in_position = True
                position_end_idx = i + hold_bars

    exits = pd.Series(exits_arr, index=df.index)
    entries = pd.Series(entries_arr, index=df.index)

    return entries, exits