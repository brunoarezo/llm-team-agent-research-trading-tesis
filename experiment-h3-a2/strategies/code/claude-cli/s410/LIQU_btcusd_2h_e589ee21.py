import numpy as np
import pandas as pd

PARAM_SPACE = {
    "vent_caida": (3, 12, "int"),
    "vent_vol": (60, 150, "int"),
    "umbral_sigma": (1.5, 3.0, "float"),
    "hold_max": (4, 20, "int"),
    "stop_sigma": (1.5, 4.0, "float"),
}


def indicators(df, vent_caida, vent_vol, umbral_sigma, hold_max, stop_sigma):
    close = df["close"]

    ret_1 = close.pct_change()
    sigma = ret_1.rolling(vent_vol).std()

    r = close / close.shift(vent_caida) - 1.0
    denom = sigma * np.sqrt(float(vent_caida))
    denom = denom.replace(0.0, np.nan)

    caida_normalizada = r / denom

    out = pd.DataFrame(index=df.index)
    out["r"] = r
    out["sigma"] = sigma
    out["caida_normalizada"] = caida_normalizada
    return out


def generate_signals(df, vent_caida, vent_vol, umbral_sigma, hold_max, stop_sigma):
    ind = indicators(df, vent_caida, vent_vol, umbral_sigma, hold_max, stop_sigma)
    caida_normalizada = ind["caida_normalizada"]
    sigma = ind["sigma"]

    low = df["low"]
    volume = df["volume"]
    close = df["close"]

    low_no_extiende = low >= low.shift(1)
    volumen_cae = volume < volume.shift(1)

    cond_entrada = (
        (caida_normalizada < -umbral_sigma) & low_no_extiende & volumen_cae
    )

    valid = cond_entrada.notna() & low_no_extiende.notna() & volumen_cae.notna()
    entradas = (cond_entrada & valid).fillna(False).astype(bool)

    n = len(df)
    salidas = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entradas.to_numpy())

    caida_arr = caida_normalizada.to_numpy()
    low_arr = low.to_numpy()
    close_arr = close.to_numpy()
    sigma_arr = sigma.to_numpy()

    umbral_medio = umbral_sigma / 2.0

    for i in entry_idx:
        low_entrada = low_arr[i]
        exit_i = None
        for j in range(i + 1, n):
            edad = j - i
            caida_j = caida_arr[j]
            sigma_j = sigma_arr[j]
            close_j = close_arr[j]

            cond_recuperacion = (not np.isnan(caida_j)) and (caida_j > -umbral_medio)
            cond_hold = edad >= hold_max
            cond_stop = (
                (not np.isnan(sigma_j))
                and (close_j < low_entrada - stop_sigma * sigma_j * low_entrada)
            )

            if cond_recuperacion or cond_hold or cond_stop:
                exit_i = j
                break

        if exit_i is not None:
            salidas.iloc[exit_i] = True
        else:
            salidas.iloc[n - 1] = True

    return entradas, salidas