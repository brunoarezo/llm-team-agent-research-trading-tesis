import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "hold_max": (5, 60, "int"),
}


def _en_solapamiento(index):
    # Solapamiento Londres-Nueva York, aprox. 13:00-16:00 UTC
    horas = index.hour
    return (horas >= 13) & (horas < 16)


def indicators(df_a, df_b, ventana, umbral_z, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    s = np.log(close_a) - np.log(close_b)
    media = s.rolling(window=ventana, min_periods=ventana).mean()
    desv = s.rolling(window=ventana, min_periods=ventana).std(ddof=0)

    z = (s - media) / desv

    banda_sup = media + umbral_z * desv
    banda_inf = media - umbral_z * desv

    solapamiento = pd.Series(_en_solapamiento(s.index), index=s.index)

    out = pd.DataFrame(
        {
            "spread": s,
            "media": media,
            "desv": desv,
            "z": z,
            "banda_sup": banda_sup,
            "banda_inf": banda_inf,
            "en_solapamiento": solapamiento,
        },
        index=s.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, hold_max)

    s = ind["spread"]
    media = ind["media"]
    z = ind["z"]
    en_solap = ind["en_solapamiento"].fillna(False)

    valido = s.notna() & media.notna() & z.notna()

    barato = valido & en_solap & (z < -umbral_z)
    caro = valido & en_solap & (z > umbral_z)

    # Cruce de s sobre su media (para salidas), evaluado en cualquier momento
    s_prev = s.shift(1)
    media_prev = media.shift(1)
    cruza_valido = s.notna() & media.notna() & s_prev.notna() & media_prev.notna()

    cruce_al_alza = cruza_valido & (s_prev <= media_prev) & (s > media)
    cruce_a_la_baja = cruza_valido & (s_prev >= media_prev) & (s < media)

    n = len(s)
    entradas_largo = pd.Series(False, index=s.index)
    entradas_corto = pd.Series(False, index=s.index)
    salidas_largo = pd.Series(False, index=s.index)
    salidas_corto = pd.Series(False, index=s.index)

    en_posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    idx_barato = barato.to_numpy()
    idx_caro = caro.to_numpy()
    idx_cruce_alza = cruce_al_alza.to_numpy()
    idx_cruce_baja = cruce_a_la_baja.to_numpy()

    entradas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion == 1:
            barras_en_posicion += 1
            # Salida de largo: s vuelve a cruzar su media (al alza) o timeout
            if idx_cruce_alza[i] or barras_en_posicion >= hold_max:
                salidas_largo_arr[i] = True
                en_posicion = 0
                barras_en_posicion = 0
        elif en_posicion == -1:
            barras_en_posicion += 1
            # Salida de corto: s vuelve a cruzar su media (a la baja) o timeout
            if idx_cruce_baja[i] or barras_en_posicion >= hold_max:
                salidas_corto_arr[i] = True
                en_posicion = 0
                barras_en_posicion = 0
        else:
            if idx_barato[i]:
                entradas_largo_arr[i] = True
                en_posicion = 1
                barras_en_posicion = 0
            elif idx_caro[i]:
                entradas_corto_arr[i] = True
                en_posicion = -1
                barras_en_posicion = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=s.index)
    entradas_corto = pd.Series(entradas_corto_arr, index=s.index)
    salidas_largo = pd.Series(salidas_largo_arr, index=s.index)
    salidas_corto = pd.Series(salidas_corto_arr, index=s.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto