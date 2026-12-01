import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_vol": (10, 40, "int"),
    "k_caida": (1.0, 3.5, "float"),
    "mult_pico": (1.3, 4.0, "float"),
    "frac_agot": (0.3, 0.9, "float"),
    "n_espera": (2, 10, "int"),
}


def indicators(df, n_vol, k_caida, mult_pico, frac_agot, n_espera):
    close = df["close"]
    volume = df["volume"]
    low = df["low"]

    ret = close.pct_change()
    sigma = ret.rolling(n_vol).std()
    vol_mediana = volume.rolling(n_vol).median()

    capitulacion = (ret < -k_caida * sigma) & (volume > mult_pico * vol_mediana)

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["sigma"] = sigma
    out["vol_mediana"] = vol_mediana
    out["capitulacion"] = capitulacion.astype(int)
    out["vol_cap_ref"] = np.where(capitulacion, volume, np.nan)
    out["low_cap_ref"] = np.where(capitulacion, low, np.nan)
    out["close_prev_cap_ref"] = np.where(capitulacion, close.shift(1), np.nan)

    return out


def generate_signals(df, n_vol, k_caida, mult_pico, frac_agot, n_espera):
    close = df["close"]
    low = df["low"]
    volume = df["volume"]
    n = len(df)

    ret = close.pct_change()
    sigma = ret.rolling(n_vol).std()
    vol_mediana = volume.rolling(n_vol).median()

    capitulacion = ((ret < -k_caida * sigma) & (volume > mult_pico * vol_mediana)).fillna(False).to_numpy()

    close_arr = close.to_numpy()
    low_arr = low.to_numpy()
    volume_arr = volume.to_numpy()

    entries = np.zeros(n, dtype=bool)

    # Para cada barra i, si es capitulacion, buscamos hacia adelante (sin
    # mirar el futuro respecto a la barra de entrada real: la señal en la
    # barra j solo usa datos de j y de la capitulacion previa, ambas ya
    # conocidas en el momento j) la primera barra de agotamiento.
    cap_indices = np.flatnonzero(capitulacion)

    for i in cap_indices:
        vol_cap = volume_arr[i]
        low_cap = low_arr[i]
        limite = min(i + n_espera, n - 1)
        for j in range(i + 1, limite + 1):
            if volume_arr[j] < frac_agot * vol_cap and close_arr[j] >= low_cap:
                entries[j] = True
                break

    entries = pd.Series(entries, index=df.index)

    return entries, pd.Series(False, index=df.index)