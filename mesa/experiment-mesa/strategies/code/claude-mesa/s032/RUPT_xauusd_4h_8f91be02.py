import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "N": (15, 50, "int"),
    "q_hi": (0.70, 0.90, "float"),
    "v_mult": (0.9, 2.4, "float"),
    "hold_max": (2, 8, "int"),
}


def indicators(df, N, q_hi, v_mult, hold_max):
    close = df["close"]
    volume = df["volume"]

    hour = df.index.hour

    # Cuantil alto y mediana de los N cierres anteriores (excluyendo la barra actual)
    prev_close = close.shift(1)
    l_level = prev_close.rolling(window=N, min_periods=N).quantile(q_hi)
    m_level = prev_close.rolling(window=N, min_periods=N).quantile(0.50)

    # Referencia de volumen: mediana de las últimas 20 barras de la misma hora
    vref = pd.Series(np.nan, index=df.index, dtype=float)
    for h in np.unique(hour):
        mask = hour == h
        vol_h = volume[mask]
        vref_h = vol_h.shift(1).rolling(window=20, min_periods=20).median()
        vref.loc[mask] = vref_h

    out = pd.DataFrame(index=df.index)
    out["L"] = l_level
    out["M"] = m_level
    out["vref"] = vref
    out["close"] = close
    out["volume"] = volume
    out["is_operable"] = hour != 0
    return out


def generate_signals(df, N, q_hi, v_mult, hold_max):
    ind = indicators(df, N, q_hi, v_mult, hold_max)

    close = df["close"]
    volume = df["volume"]
    operable = ind["is_operable"].to_numpy()
    L = ind["L"].to_numpy()
    M = ind["M"].to_numpy()
    vref = ind["vref"].to_numpy()
    close_arr = close.to_numpy()
    volume_arr = volume.to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_since_entry = 0
    bars_since_last_signal = None  # para re-armado de 3 barras

    for t in range(n):
        if not operable[t]:
            # en barras no operables, si estamos en posición, siguen pasando barras
            if in_position:
                bars_since_entry += 1
            if bars_since_last_signal is not None:
                bars_since_last_signal += 1
            continue

        # condición de entrada
        if not in_position:
            valid_data = (
                not math.isnan(L[t]) if not isinstance(L[t], float) or not math.isnan(L[t]) else False
            )
            cond_data_ok = (
                not np.isnan(L[t]) and not np.isnan(M[t]) and not np.isnan(vref[t])
            )
            if cond_data_ok:
                rearm_ok = (bars_since_last_signal is None) or (bars_since_last_signal > 3)
                cond_price = close_arr[t] > L[t]
                cond_vol = volume_arr[t] > v_mult * vref[t]

                if cond_price and rearm_ok and cond_vol:
                    entries[t] = True
                    in_position = True
                    bars_since_entry = 0
                    bars_since_last_signal = 0
                else:
                    if bars_since_last_signal is not None:
                        bars_since_last_signal += 1
            else:
                if bars_since_last_signal is not None:
                    bars_since_last_signal += 1
        else:
            # gestionamos la posición abierta: evaluamos salida en barra operable
            bars_since_entry += 1
            cond_hold = bars_since_entry >= hold_max
            cond_struct = (not np.isnan(M[t])) and (close_arr[t] < M[t])

            if cond_hold or cond_struct:
                exits[t] = True
                in_position = False
                bars_since_entry = 0

            if bars_since_last_signal is not None:
                bars_since_last_signal += 1

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s