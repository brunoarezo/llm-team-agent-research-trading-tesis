import numpy as np
import pandas as pd

PARAM_SPACE = {
    "caida_win": (2, 8, "int"),
    "vol_win": (10, 60, "int"),
    "k_caida": (1.0, 4.0, "float"),
    "ma_slow": (50, 300, "int"),
    "tp_sigma": (0.3, 2.5, "float"),
}


def indicators(df, caida_win, vol_win, k_caida, ma_slow, tp_sigma):
    close = df["close"]
    log_ret1 = np.log(close / close.shift(1))

    # retorno acumulado de las ultimas caida_win barras, en log
    ret_n = np.log(close / close.shift(caida_win))

    # volatilidad de los retornos 1h (usando solo datos pasados) escalada a caida_win barras
    sigma_1h = log_ret1.rolling(vol_win).std()
    sigma = sigma_1h * np.sqrt(caida_win)

    # z-score de la caida en unidades de volatilidad
    z_caida = ret_n / sigma.replace(0, np.nan)

    ma = close.rolling(ma_slow).mean()

    out = pd.DataFrame(index=df.index)
    out["ret_n"] = ret_n
    out["sigma"] = sigma
    out["z_caida"] = z_caida
    out["ma_slow"] = ma
    out["tendencia_alcista"] = close > ma
    return out


def generate_signals(df, caida_win, vol_win, k_caida, ma_slow, tp_sigma):
    close = df["close"]
    ind = indicators(df, caida_win, vol_win, k_caida, ma_slow, tp_sigma)

    z_caida = ind["z_caida"]
    sigma = ind["sigma"]
    tendencia_alcista = ind["tendencia_alcista"]

    condicion_caida = z_caida < -k_caida
    entries = (condicion_caida & tendencia_alcista).fillna(False)

    n = len(df)
    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    sigma_arr = sigma.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    in_pos = False
    entry_idx = -1
    entry_price = np.nan
    entry_sigma = np.nan
    max_hold = int(round(3 * ma_slow / ma_slow))  # placeholder, overwritten below

    # max_hold se define en funcion de caida_win y vol_win para mantenerlo
    # como comportamiento fijo y razonable respecto a la escala temporal
    # de la senal, sin agregar un sexto parametro libre.
    max_hold_bars = max(caida_win * 4, 8)

    for i in range(n):
        if in_pos:
            ret_abierto = np.log(close_arr[i] / entry_price) if entry_price > 0 else 0.0
            objetivo = tp_sigma * entry_sigma if not np.isnan(entry_sigma) else np.inf
            if (ret_abierto >= objetivo) or ((i - entry_idx) >= max_hold_bars):
                exits_arr[i] = True
                in_pos = False
                entry_idx = -1
                entry_price = np.nan
                entry_sigma = np.nan
                # no reabrir en la misma barra de salida
                continue

        if (not in_pos) and entries_arr[i] and not np.isnan(sigma_arr[i]) and sigma_arr[i] > 0:
            in_pos = True
            entry_idx = i
            entry_price = close_arr[i]
            entry_sigma = sigma_arr[i]

    exits = pd.Series(exits_arr, index=df.index)
    # las entradas solo son validas cuando sigma es valido (evita NaN/inf)
    entries = entries & sigma.notna() & (sigma > 0)

    return entries, exits