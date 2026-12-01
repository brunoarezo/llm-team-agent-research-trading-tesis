import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_inicio": (8, 16, "int"),
    "n": (6, 20, "int"),
    "m": (30, 100, "int"),
    "h": (3, 12, "int"),
    "t": (0.8, 2.5, "float"),
}


def indicators(df, hora_inicio, n, m, h, t):
    close = df["close"]

    ret_1 = close.pct_change()
    ret_n = close.pct_change(n)
    sma_m = close.rolling(m, min_periods=m).mean()
    vol_n = ret_1.rolling(n, min_periods=n).std()

    weekday = df.index.weekday  # 0=lunes ... 6=domingo
    hour = df.index.hour

    out = pd.DataFrame(index=df.index)
    out["ret_n"] = ret_n
    out["sma_m"] = sma_m
    out["vol_n"] = vol_n
    out["weekday"] = weekday
    out["hour"] = hour
    return out


def generate_signals(df, hora_inicio, n, m, h, t):
    close = df["close"]
    ind = indicators(df, hora_inicio, n, m, h, t)

    weekday = ind["weekday"]
    hour = ind["hour"]

    dia_valido = weekday.isin([2, 3])  # miercoles, jueves
    hora_valida = hour >= hora_inicio
    debilidad_previa = ind["ret_n"] < 0
    estructura_alcista = close > ind["sma_m"]

    entries = dia_valido & hora_valida & debilidad_previa & estructura_alcista
    entries = entries.fillna(False)

    n_bars = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = close.to_numpy()
    vol_vals = ind["vol_n"].to_numpy()

    for i in entry_idx:
        entry_price = close_vals[i]
        vol_at_entry = vol_vals[i]
        if not np.isfinite(vol_at_entry) or vol_at_entry <= 0:
            vol_at_entry = 0.0

        time_exit = min(i + h, n_bars - 1)

        exit_j = time_exit
        for j in range(i + 1, time_exit + 1):
            cur_ret = (close_vals[j] / entry_price) - 1.0
            if vol_at_entry > 0:
                if cur_ret >= t * vol_at_entry or cur_ret <= -t * vol_at_entry:
                    exit_j = j
                    break

        exits.iloc[exit_j] = True

    return entries, exits