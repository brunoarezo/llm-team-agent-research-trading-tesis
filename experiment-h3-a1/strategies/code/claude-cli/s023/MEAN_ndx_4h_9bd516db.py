import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_caida": (5, 30, "int"),
    "n_vol": (20, 80, "int"),
    "umbral_sigma": (1.0, 4.0, "float"),
    "vol_lookback": (100, 400, "int"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, n_caida, n_vol, umbral_sigma, vol_lookback, hold_max):
    close = df["close"]
    log_close = np.log(close)

    log_ret = log_close.diff()

    r_k = log_close - log_close.shift(n_caida)

    sigma_t = log_ret.rolling(window=n_vol, min_periods=n_vol).std()

    z_score = r_k / (sigma_t * np.sqrt(n_caida))

    sigma_median = sigma_t.rolling(
        window=vol_lookback, min_periods=vol_lookback
    ).median()

    sma_caida = close.rolling(window=n_caida, min_periods=n_caida).mean()

    out = pd.DataFrame(index=df.index)
    out["log_close"] = log_close
    out["r_k"] = r_k
    out["sigma_t"] = sigma_t
    out["z_score"] = z_score
    out["sigma_median"] = sigma_median
    out["vol_elevada"] = sigma_t > sigma_median
    out["sma_caida"] = sma_caida
    return out


def generate_signals(df, n_caida, n_vol, umbral_sigma, vol_lookback, hold_max):
    ind = indicators(df, n_caida, n_vol, umbral_sigma, vol_lookback, hold_max)
    close = df["close"]

    caida_anomala = ind["z_score"] < -umbral_sigma
    vol_elevada = ind["vol_elevada"]

    entries = (caida_anomala & vol_elevada).fillna(False)

    recupero_nivel = close > ind["sma_caida"]

    n = len(df)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    entries_arr = entries.to_numpy()
    recupero_arr = recupero_nivel.fillna(False).to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            if recupero_arr[i] or barras_en_posicion >= hold_max:
                exits_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0
                continue

        if not en_posicion and entries_arr[i]:
            en_posicion = True
            barras_en_posicion = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits