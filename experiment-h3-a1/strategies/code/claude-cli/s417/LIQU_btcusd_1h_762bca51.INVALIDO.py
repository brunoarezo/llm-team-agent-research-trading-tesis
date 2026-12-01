import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_caida": (1.0, 4.0, "float"),
    "ventana_vol": (20, 150, "int"),
    "frac_tics": (0.3, 1.0, "float"),
    "ventana_tics": (24, 200, "int"),
    "hold_max": (2, 36, "int"),
}


def indicators(df, umbral_caida, ventana_vol, frac_tics, ventana_tics, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ret = close.pct_change()

    # La desviación típica se calcula con el histórico PREVIO a la barra actual
    # (shift(1) antes del rolling): si se incluyera el propio retorno extremo de
    # la purga dentro de la ventana, el umbral se infla con el propio evento que
    # se quiere detectar y la señal deja de disparar nunca. Así el umbral refleja
    # la volatilidad "normal" previa, no la barra de caída en sí.
    vol_std = ret.shift(1).rolling(ventana_vol, min_periods=ventana_vol).std()
    umbral_ret = -umbral_caida * vol_std

    # Mediana de volumen de tics también calculada sobre el histórico previo,
    # excluyendo la barra actual, por la misma razón.
    med_tics = volume.shift(1).rolling(ventana_tics, min_periods=ventana_tics).median()
    ratio_tics = volume / med_tics

    rango = high - low
    rango_seguro = rango.where(rango > 0)
    pos_en_rango = (close - low) / rango_seguro  # 0 = cierre en el mínimo, 1 = en el máximo

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["vol_std"] = vol_std
    out["umbral_ret"] = umbral_ret
    out["volume"] = volume
    out["med_tics"] = med_tics
    out["ratio_tics"] = ratio_tics
    out["pos_en_rango"] = pos_en_rango
    return out


def generate_signals(df, umbral_caida, ventana_vol, frac_tics, ventana_tics, hold_max):
    ind = indicators(df, umbral_caida, ventana_vol, frac_tics, ventana_tics, hold_max)

    cond_caida = ind["ret"] < ind["umbral_ret"]
    cond_tics_bajos = ind["ratio_tics"] < frac_tics
    cond_cierre_bajo = ind["pos_en_rango"] <= (1.0 / 3.0)

    entradas = (cond_caida & cond_tics_bajos & cond_cierre_bajo).fillna(False)

    high = df["high"].values
    close = df["close"].values
    n = len(df)

    entradas_arr = entradas.values
    salidas_arr = np.zeros(n, dtype=bool)

    en_posicion = False
    max_barra_entrada = np.nan
    barras_en_posicion = 0

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            if close[i] > max_barra_entrada or barras_en_posicion >= hold_max:
                salidas_arr[i] = True
                en_posicion = False

        if (not en_posicion) and entradas_arr[i]:
            en_posicion = True
            max_barra_entrada = high[i]
            barras_en_posicion = 0

    salidas = pd.Series(salidas_arr, index=df.index)

    return entradas, salidas