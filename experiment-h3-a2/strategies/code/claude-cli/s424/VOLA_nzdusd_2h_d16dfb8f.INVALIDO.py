import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_corta": (4, 24, "int"),
    "vol_larga": (40, 200, "int"),
    "ratio_pico": (1.3, 3.2, "float"),
    "hold_max": (8, 60, "int"),
    "factor_stop": (1.1, 2.2, "float"),
}


def indicators(df, vol_corta, vol_larga, ratio_pico, hold_max, factor_stop):
    close = df["close"]
    log_ret = np.log(close / close.shift(1))

    vol_corta_s = log_ret.rolling(vol_corta).std()
    vol_larga_s = log_ret.rolling(vol_larga).std()

    ratio = vol_corta_s / vol_larga_s

    media_larga = close.rolling(vol_larga).mean()

    # Pico detectado en alguna de las últimas 3 barras (incluyendo la actual
    # desplazada 1, 2 o 3 barras atrás), usando solo información pasada.
    pico_hace_1 = ratio.shift(1) >= ratio_pico
    pico_hace_2 = ratio.shift(2) >= ratio_pico
    pico_hace_3 = ratio.shift(3) >= ratio_pico
    hubo_pico_reciente = pico_hace_1 | pico_hace_2 | pico_hace_3

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["vol_corta"] = vol_corta_s
    out["vol_larga"] = vol_larga_s
    out["ratio"] = ratio
    out["media_larga"] = media_larga
    out["hubo_pico_reciente"] = hubo_pico_reciente
    out["ratio_normalizandose"] = hubo_pico_reciente & (ratio < ratio_pico)
    out["close_bajo_media"] = close < media_larga
    return out


def generate_signals(df, vol_corta, vol_larga, ratio_pico, hold_max, factor_stop):
    ind = indicators(df, vol_corta, vol_larga, ratio_pico, hold_max, factor_stop)
    close = df["close"]

    ratio = ind["ratio"]
    media_larga = ind["media_larga"]

    setup = ind["ratio_normalizandose"] & ind["close_bajo_media"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_pos = False
    entry_idx = -1

    for i in range(n):
        if not in_pos:
            # Señal generada en la barra anterior -> entra en la barra actual
            if i > 0 and setup.iloc[i - 1]:
                entries.iloc[i] = True
                in_pos = True
                entry_idx = i
        else:
            bars_held = i - entry_idx
            ratio_i = ratio.iloc[i]
            cerrar = False

            # Objetivo de normalización alcanzado
            if not np.isnan(media_larga.iloc[i]) and close.iloc[i] >= media_larga.iloc[i]:
                cerrar = True

            # Tiempo máximo en la operación
            if bars_held >= hold_max:
                cerrar = True

            # La dislocación continúa: la varianza vuelve a expandirse fuerte
            if not np.isnan(ratio_i) and ratio_i >= ratio_pico * factor_stop:
                cerrar = True

            if cerrar:
                exits.iloc[i] = True
                in_pos = False
                entry_idx = -1

    return entries, exits