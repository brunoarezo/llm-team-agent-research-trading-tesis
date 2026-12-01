import pandas as pd
import numpy as np

PARAM_SPACE = {
    "rango_mediana_periodo": (50, 400, "int"),
    "m_umbral_rango": (1.2, 3.5, "float"),
    "n_minimo_periodo": (5, 60, "int"),
    "volumen_periodo": (50, 400, "int"),
    "hold_max": (3, 60, "int"),
}


def indicators(df, rango_mediana_periodo, m_umbral_rango, n_minimo_periodo, volumen_periodo, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    rango = high - low

    mediana_rango = rango.rolling(rango_mediana_periodo, min_periods=rango_mediana_periodo).median()
    mediana_volumen = volume.rolling(volumen_periodo, min_periods=volumen_periodo).median()

    minimo_movil = low.rolling(n_minimo_periodo, min_periods=n_minimo_periodo).min()

    punto_medio = low + rango / 2.0

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["mediana_rango"] = mediana_rango
    out["ratio_rango"] = rango / mediana_rango
    out["mediana_volumen"] = mediana_volumen
    out["minimo_movil"] = minimo_movil
    out["es_minimo_de_n"] = (low <= minimo_movil)
    out["punto_medio"] = punto_medio
    out["cierre_sobre_medio"] = close > punto_medio
    out["volumen_sobre_mediana"] = volume > mediana_volumen

    return out


def generate_signals(df, rango_mediana_periodo, m_umbral_rango, n_minimo_periodo, volumen_periodo, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    ind = indicators(df, rango_mediana_periodo, m_umbral_rango, n_minimo_periodo, volumen_periodo, hold_max)

    rango_amplio = ind["ratio_rango"] > m_umbral_rango
    minimo_de_periodo = ind["es_minimo_de_n"]
    rechazo_cierre = ind["cierre_sobre_medio"]
    volumen_confirma = ind["volumen_sobre_mediana"]

    condicion_valida = ind["mediana_rango"].notna() & ind["minimo_movil"].notna() & ind["mediana_volumen"].notna()

    entradas = rango_amplio & minimo_de_periodo & rechazo_cierre & volumen_confirma & condicion_valida
    entradas = entradas.fillna(False)

    n = len(df)
    salidas = pd.Series(False, index=df.index)

    entry_high = np.where(entradas.values, high.values, np.nan)
    entry_low = np.where(entradas.values, low.values, np.nan)

    en_posicion = False
    nivel_alto = np.nan
    nivel_bajo = np.nan
    barras_en_posicion = 0

    entradas_arr = entradas.values
    close_arr = close.values
    high_arr = high.values
    low_arr = low.values

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            salida_objetivo = high_arr[i] > nivel_alto
            salida_invalidacion = close_arr[i] < nivel_bajo
            salida_tiempo = barras_en_posicion >= hold_max

            if salida_objetivo or salida_invalidacion or salida_tiempo:
                salidas.iloc[i] = True
                en_posicion = False
                nivel_alto = np.nan
                nivel_bajo = np.nan
                barras_en_posicion = 0
            continue

        if entradas_arr[i]:
            en_posicion = True
            nivel_alto = entry_high[i]
            nivel_bajo = entry_low[i]
            barras_en_posicion = 0

    return entradas, salidas