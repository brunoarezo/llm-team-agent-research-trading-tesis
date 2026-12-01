import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_vol": (10, 60, "int"),
    "k_sigma": (1.0, 3.0, "float"),
    "v_max": (0.4, 1.2, "float"),
    "stop_sigma": (1.0, 4.0, "float"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, n_vol, k_sigma, v_max, stop_sigma, hold_max):
    close = df["close"]
    volume = df["volume"]

    log_ret = np.log(close / close.shift(1))

    sigma_r = log_ret.rolling(n_vol).std()

    vol_media = volume.rolling(n_vol).mean()
    v_rel = volume / vol_media

    min_n = close.shift(1).rolling(n_vol).min()

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["sigma_r"] = sigma_r
    out["v_rel"] = v_rel
    out["min_n"] = min_n
    out["umbral_caida"] = -k_sigma * sigma_r
    return out


def generate_signals(df, n_vol, k_sigma, v_max, stop_sigma, hold_max):
    close = df["close"]
    high = df["high"]

    ind = indicators(df, n_vol, k_sigma, v_max, stop_sigma, hold_max)
    log_ret = ind["log_ret"]
    sigma_r = ind["sigma_r"]
    v_rel = ind["v_rel"]
    min_n = ind["min_n"]

    condicion_caida = log_ret < (-k_sigma * sigma_r)
    condicion_baja_actividad = v_rel < v_max
    condicion_suelo_intacto = close > min_n

    entries_raw = (
        condicion_caida
        & condicion_baja_actividad
        & condicion_suelo_intacto
    ).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    precio_entrada = np.nan
    high_senal = np.nan
    sigma_entrada = np.nan
    barras_en_posicion = 0

    close_vals = close.values
    high_vals = high.values
    sigma_vals = sigma_r.values
    entries_raw_vals = entries_raw.values

    for i in range(n):
        if not en_posicion:
            if entries_raw_vals[i]:
                en_posicion = True
                precio_entrada = close_vals[i]
                high_senal = high_vals[i]
                sigma_entrada = sigma_vals[i]
                barras_en_posicion = 0
                entries.iloc[i] = True
        else:
            barras_en_posicion += 1

            ret_acumulado = (
                np.log(close_vals[i] / precio_entrada)
                if precio_entrada and precio_entrada > 0
                else 0.0
            )

            sigma_valida = sigma_entrada if not np.isnan(sigma_entrada) else 0.0

            condicion_objetivo = close_vals[i] > high_senal
            condicion_stop = (
                ret_acumulado < (-stop_sigma * sigma_valida)
                if sigma_valida > 0
                else False
            )
            condicion_tiempo = barras_en_posicion >= hold_max

            if condicion_objetivo or condicion_stop or condicion_tiempo:
                exits.iloc[i] = True
                en_posicion = False
                precio_entrada = np.nan
                high_senal = np.nan
                sigma_entrada = np.nan
                barras_en_posicion = 0

    return entries, exits