import pandas as pd
import numpy as np

PARAM_SPACE = {
    "tercio_bajo": (0.15, 0.45, "float"),
    "racha_barras": (2, 8, "int"),
    "caida_min_bps": (20, 200, "float"),
    "hold_max": (2, 15, "int"),
}


def indicators(df, tercio_bajo, racha_barras, caida_min_bps, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rango = (high - low).replace(0, np.nan)
    pos_en_rango = (close - low) / rango
    pos_en_rango = pos_en_rango.fillna(1.0)

    barra_debil = (pos_en_rango < tercio_bajo).astype(int)

    # Contador de barras débiles consecutivas (incluye la barra actual)
    racha = barra_debil.copy().astype(float)
    grp = (barra_debil == 0).cumsum()
    racha = barra_debil.groupby(grp).cumsum()

    # Retorno acumulado de las últimas racha_barras barras cerradas (en bps)
    ret_acum_bps = (close / close.shift(racha_barras) - 1.0) * 10000.0

    out = pd.DataFrame(index=df.index)
    out["pos_en_rango"] = pos_en_rango
    out["barra_debil"] = barra_debil
    out["racha_debil"] = racha
    out["ret_acum_bps"] = ret_acum_bps
    return out


def generate_signals(df, tercio_bajo, racha_barras, caida_min_bps, hold_max):
    ind = indicators(df, tercio_bajo, racha_barras, caida_min_bps, hold_max)

    racha_ok = ind["racha_debil"] >= racha_barras
    caida_ok = ind["ret_acum_bps"] <= -caida_min_bps

    senal_cruda = (racha_ok & caida_ok).fillna(False)

    # La entrada ocurre en la apertura de la barra SIGUIENTE a la señal:
    # desplazamos la señal (ya basada solo en barras cerradas) un paso adelante.
    entries = senal_cruda.shift(1).fillna(False).astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    close = df["close"].values
    entries_arr = entries.values

    en_posicion = False
    close_senal = np.nan
    barras_en_pos = 0

    for i in range(n):
        if not en_posicion and entries_arr[i]:
            en_posicion = True
            barras_en_pos = 0
            # close de la barra de señal es el close de la barra anterior a la entrada
            close_senal = close[i - 1] if i > 0 else close[i]
            continue

        if en_posicion:
            barras_en_pos += 1
            condicion_salida = close[i] > close_senal
            if condicion_salida or barras_en_pos >= hold_max:
                exits.iloc[i] = True
                en_posicion = False
                close_senal = np.nan
                barras_en_pos = 0

    return entries, exits