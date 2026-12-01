import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ret_n": (2, 12, "int"),
    "vol_n": (20, 120, "int"),
    "k_entry": (1.0, 4.0, "float"),
    "exit_ma": (5, 60, "int"),
    "hold_max": (4, 96, "int"),
}


def indicators(df, ret_n, vol_n, k_entry, exit_ma, hold_max):
    close = df["close"]
    volume = df["volume"]

    log_ret_1 = np.log(close / close.shift(1))

    # retorno logarítmico acumulado de las últimas ret_n barras (cerradas)
    ret_cum = np.log(close / close.shift(ret_n))

    # desviación estándar de los retornos de ret_n barras, sobre ventana de vol_n barras
    roll_std = ret_cum.rolling(window=vol_n, min_periods=vol_n).std()

    # umbral de caída extrema
    threshold = -k_entry * roll_std

    # mediana de volumen de las últimas vol_n barras (excluyendo la barra actual para no mirar el futuro,
    # pero incluyendo la barra que cierra el tramo se logra comparando volume actual contra mediana de
    # ventana previa cerrada, shift(1) para no usar la propia barra en el cálculo de la mediana)
    vol_median = volume.rolling(window=vol_n, min_periods=vol_n).median().shift(1)

    ma_exit = close.rolling(window=exit_ma, min_periods=exit_ma).mean()

    out = pd.DataFrame(index=df.index)
    out["log_ret_1"] = log_ret_1
    out["ret_cum"] = ret_cum
    out["roll_std"] = roll_std
    out["threshold"] = threshold
    out["vol_median"] = vol_median
    out["volume"] = volume
    out["ma_exit"] = ma_exit
    out["close"] = close

    return out


def generate_signals(df, ret_n, vol_n, k_entry, exit_ma, hold_max):
    ind = indicators(df, ret_n, vol_n, k_entry, exit_ma, hold_max)

    close = ind["close"]
    ret_cum = ind["ret_cum"]
    threshold = ind["threshold"]
    volume = ind["volume"]
    vol_median = ind["vol_median"]
    ma_exit = ind["ma_exit"]

    valid = ret_cum.notna() & threshold.notna() & vol_median.notna() & ma_exit.notna()

    entry_condition = (ret_cum < threshold) & (volume > vol_median) & valid

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1

    close_vals = close.values
    ma_vals = ma_exit.values
    entry_cond_vals = entry_condition.values
    n = len(df)

    for i in range(n):
        if not in_position:
            if entry_cond_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
        else:
            bars_held = i - entry_idx
            recovered = (not math.isnan(ma_vals[i])) and (close_vals[i] >= ma_vals[i])
            timed_out = bars_held >= hold_max
            if recovered or timed_out:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1

    return entries, exits