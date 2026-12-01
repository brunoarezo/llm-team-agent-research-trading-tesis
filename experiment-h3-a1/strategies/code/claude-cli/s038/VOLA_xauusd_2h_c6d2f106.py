import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_corta": (4, 14, "int"),
    "n_larga": (30, 90, "int"),
    "k_vol": (1.3, 3.0, "float"),
    "lookback_pico": (2, 6, "int"),
    "max_barras": (5, 40, "int"),
}


def indicators(df, n_corta, n_larga, k_vol, lookback_pico, max_barras):
    close = df["close"]
    ret = close.pct_change()

    vol_corta = ret.rolling(n_corta).std()
    vol_larga = ret.rolling(n_larga).std()

    ratio = vol_corta / vol_larga
    expansion = ratio >= k_vol

    # ¿hubo expansión en alguna de las últimas lookback_pico barras (incluida la actual)?
    expansion_reciente = expansion.rolling(lookback_pico).max().astype(bool)

    vol_corta_contrayendo = vol_corta < vol_corta.shift(1)

    ret_acumulado = close.pct_change(n_corta)

    out = pd.DataFrame(index=df.index)
    out["vol_corta"] = vol_corta
    out["vol_larga"] = vol_larga
    out["ratio_vol"] = ratio
    out["expansion_reciente"] = expansion_reciente
    out["vol_corta_contrayendo"] = vol_corta_contrayendo
    out["ret_acumulado"] = ret_acumulado

    return out


def generate_signals(df, n_corta, n_larga, k_vol, lookback_pico, max_barras):
    ind = indicators(df, n_corta, n_larga, k_vol, lookback_pico, max_barras)

    cond_pico_reciente = ind["expansion_reciente"]
    cond_contraccion = ind["vol_corta_contrayendo"]
    cond_caida = ind["ret_acumulado"] < 0

    entries = (cond_pico_reciente & cond_contraccion & cond_caida).fillna(False)

    vol_bajo_larga = ind["vol_corta"] < ind["vol_larga"]
    vol_bajo_larga = vol_bajo_larga.fillna(False)

    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    entries_arr = entries.to_numpy()
    vol_bajo_arr = vol_bajo_larga.to_numpy()
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if en_posicion:
            barras_en_posicion += 1
            if vol_bajo_arr[i] or barras_en_posicion >= max_barras:
                exits_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0
        elif entries_arr[i]:
            en_posicion = True
            barras_en_posicion = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits