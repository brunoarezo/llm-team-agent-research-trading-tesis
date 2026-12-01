import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (10, 100, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "factor_vol": (1.0, 3.0, "float"),
    "ventana_larga": (50, 500, "int"),
    "max_barras": (5, 100, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, factor_vol, ventana_larga, max_barras):
    idx = df_a.index

    log_close_a = np.log(df_a["close"])
    log_close_b = np.log(df_b["close"])
    spread = log_close_a + log_close_b

    media = spread.rolling(ventana, min_periods=ventana).mean()
    desviacion = spread.rolling(ventana, min_periods=ventana).std(ddof=0)
    zscore = (spread - media) / desviacion

    log_high_a = np.log(df_a["high"])
    log_low_a = np.log(df_a["low"])
    log_high_b = np.log(df_b["high"])
    log_low_b = np.log(df_b["low"])

    high_spread = log_high_a + log_high_b
    low_spread = log_low_a + log_low_b
    close_prev = spread.shift(1)

    rango1 = high_spread - low_spread
    rango2 = (high_spread - close_prev).abs()
    rango3 = (low_spread - close_prev).abs()
    rango_verdadero = pd.concat([rango1, rango2, rango3], axis=1).max(axis=1)

    atr_corta = rango_verdadero.rolling(ventana, min_periods=ventana).mean()
    atr_mediana_larga = atr_corta.rolling(ventana_larga, min_periods=ventana_larga).median()

    df = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desviacion": desviacion,
            "zscore": zscore,
            "rango_verdadero": rango_verdadero,
            "atr_corta": atr_corta,
            "atr_mediana_larga": atr_mediana_larga,
        },
        index=idx,
    )
    return df


def generate_signals(df_a, df_b, ventana, umbral_z, factor_vol, ventana_larga, max_barras):
    df = indicators(df_a, df_b, ventana, umbral_z, factor_vol, ventana_larga, max_barras)
    idx = df.index
    n = len(df)

    z = df["zscore"].to_numpy()
    atr_corta = df["atr_corta"].to_numpy()
    atr_mediana_larga = df["atr_mediana_larga"].to_numpy()

    filtro_vol = atr_corta <= (factor_vol * atr_mediana_larga)
    filtro_vol = np.where(np.isnan(atr_corta) | np.isnan(atr_mediana_larga), False, filtro_vol)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    posicion = 0
    barras_en_posicion = 0

    for i in range(n):
        zi = z[i]
        zi_valido = not np.isnan(zi)

        if posicion == 0:
            if zi_valido and filtro_vol[i]:
                if zi < -umbral_z:
                    entradas_largo[i] = True
                    posicion = 1
                    barras_en_posicion = 0
                elif zi > umbral_z:
                    entradas_corto[i] = True
                    posicion = -1
                    barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if (zi_valido and zi >= 0.0) or barras_en_posicion >= max_barras:
                salidas_largo[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if (zi_valido and zi <= 0.0) or barras_en_posicion >= max_barras:
                salidas_corto[i] = True
                posicion = 0
                barras_en_posicion = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto