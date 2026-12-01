import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_caida": (3, 12, "int"),
    "n_vol": (20, 80, "int"),
    "k_sigma": (1.5, 4.0, "float"),
    "vol_mult": (1.2, 3.5, "float"),
    "rec_frac": (0.3, 0.9, "float"),
}

HOLD_MAX = 12  # barras (fijo, no libre; ~6h en 30min)


def indicators(df, n_caida, n_vol, k_sigma, vol_mult, rec_frac):
    close = df["close"]
    volume = df["volume"]

    log_ret_1 = np.log(close / close.shift(1))

    ret_n = np.log(close / close.shift(n_caida))

    sigma = log_ret_1.rolling(n_vol).std()

    umbral_caida = -k_sigma * sigma * math.sqrt(n_caida)

    vol_media = volume.rolling(n_vol).mean()
    vol_ratio = volume / vol_media

    out = pd.DataFrame(index=df.index)
    out["ret_n"] = ret_n
    out["sigma"] = sigma
    out["umbral_caida"] = umbral_caida
    out["vol_ratio"] = vol_ratio
    out["vol_mult_umbral"] = vol_mult
    out["close_prev_impulso"] = close.shift(n_caida)
    return out


def generate_signals(df, n_caida, n_vol, k_sigma, vol_mult, rec_frac):
    close = df["close"]
    ind = indicators(df, n_caida, n_vol, k_sigma, vol_mult, rec_frac)

    cond_caida = ind["ret_n"] < ind["umbral_caida"]
    cond_volumen = ind["vol_ratio"] > vol_mult

    entries = (cond_caida & cond_volumen).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = close.to_numpy()
    close_prev_impulso_vals = ind["close_prev_impulso"].to_numpy()

    for i in entry_idx:
        precio_entrada = close_vals[i]
        precio_previo_impulso = close_prev_impulso_vals[i]

        if np.isnan(precio_previo_impulso):
            continue

        desplazamiento = precio_previo_impulso - precio_entrada
        if desplazamiento <= 0:
            continue

        objetivo = precio_entrada + rec_frac * desplazamiento

        limite = min(i + HOLD_MAX, n - 1)
        salida_idx = limite  # por defecto, salida por tiempo máximo

        for j in range(i + 1, limite + 1):
            if close_vals[j] >= objetivo:
                salida_idx = j
                break

        exits.iloc[salida_idx] = True

    return entries, exits