import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vol_len": (10, 100, "int"),
    "k_sigma": (1.0, 3.0, "float"),
    "trend_len": (10, 100, "int"),
    "hold": (2, 24, "int"),
    "stop_sigma": (0.5, 3.0, "float"),
}


def indicators(df, vol_len, k_sigma, trend_len, hold, stop_sigma):
    close = df["close"]

    r = np.log(close / close.shift(1))
    # desviacion tipica de los retornos de las 'vol_len' barras cerradas
    # PREVIAS a la actual (excluye r de la barra en curso -> sin fuga de futuro)
    sig = r.shift(1).rolling(vol_len).std()
    trend_sma = close.rolling(trend_len).mean()
    norm_ret = r / sig

    out = pd.DataFrame(index=df.index)
    out["r"] = r
    out["sig"] = sig
    out["trend_sma"] = trend_sma
    out["norm_ret"] = norm_ret
    return out


def generate_signals(df, vol_len, k_sigma, trend_len, hold, stop_sigma):
    ind = indicators(df, vol_len, k_sigma, trend_len, hold, stop_sigma)
    r = ind["r"]
    sig = ind["sig"]
    trend_sma = ind["trend_sma"]

    close = df["close"]
    low = df["low"]

    # ventana fija de solape Londres-Nueva York (hora del dato, asumida UTC).
    # No es un parametro libre: es una restriccion economica fija sobre CUANDO
    # se persigue el impulso, no una perilla de ajuste de la senal.
    hour_start = 12
    hour_end = 16
    hours = df.index.hour

    candidate = (
        (r > k_sigma * sig)
        & (hours >= hour_start)
        & (hours <= hour_end)
        & (close > trend_sma)
    )
    candidate = candidate.fillna(False).values

    close_vals = close.values
    low_vals = low.values
    sig_vals = sig.values

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_low = np.nan
    max_close = np.nan
    bars_since_entry = 0

    for i in range(n):
        if not in_position:
            if candidate[i] and not np.isnan(sig_vals[i]):
                entries[i] = True
                in_position = True
                entry_low = low_vals[i]
                max_close = close_vals[i]
                bars_since_entry = 0
        else:
            bars_since_entry += 1
            if close_vals[i] > max_close:
                max_close = close_vals[i]

            do_exit = False
            # 1) objetivo temporal corto agotado
            if bars_since_entry >= hold:
                do_exit = True
            # 2) la continuacion no se materializo
            elif close_vals[i] < entry_low:
                do_exit = True
            # 3) retroceso desde el maximo alcanzado, normalizado por volatilidad
            elif not np.isnan(sig_vals[i]) and close_vals[i] < max_close * (
                1.0 - stop_sigma * sig_vals[i]
            ):
                do_exit = True

            if do_exit:
                exits[i] = True
                in_position = False
                entry_low = np.nan
                max_close = np.nan
                bars_since_entry = 0
            # si no hay salida, no se emite otra entrada aunque candidate[i]
            # sea True (sin entradas encadenadas)

    entries = pd.Series(entries, index=df.index, dtype=bool)
    exits = pd.Series(exits, index=df.index, dtype=bool)
    return entries, exits