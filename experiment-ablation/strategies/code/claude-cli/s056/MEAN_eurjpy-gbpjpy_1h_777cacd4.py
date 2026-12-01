import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "max_barras": (5, 60, "int"),
    "factor_vol": (0.5, 1.5, "float"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, max_barras, factor_vol):
    idx = df_a.index.intersection(df_b.index).sort_values()

    close_a = df_a.loc[idx, "close"].astype(float)
    close_b = df_b.loc[idx, "close"].astype(float)

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = spread.rolling(window=ventana, min_periods=ventana).std(ddof=1)
    desviacion_segura = desviacion.replace(0.0, np.nan)
    z = (spread - media) / desviacion_segura

    ventana_larga = ventana * 4
    vol_mediana = desviacion.rolling(window=ventana_larga, min_periods=ventana_larga).median()
    vol_ok = desviacion > (factor_vol * vol_mediana)

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desviacion": desviacion,
            "z": z,
            "vol_mediana": vol_mediana,
            "vol_ok": vol_ok.astype(bool),
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, max_barras, factor_vol):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, max_barras, factor_vol)
    idx = ind.index
    n = len(idx)

    z = ind["z"].to_numpy(copy=True)
    vol_ok = ind["vol_ok"].to_numpy(copy=True)
    valido = np.isfinite(z) & vol_ok

    # Arrays propios y escribibles: nunca vistas de pandas/numpy de solo lectura.
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z[i]
        if not np.isfinite(zi):
            continue

        if posicion == 0:
            if valido[i] and zi < -umbral_entrada:
                entradas_largo[i] = True
                posicion = 1
                barras_en_pos = 0
            elif valido[i] and zi > umbral_entrada:
                entradas_corto[i] = True
                posicion = -1
                barras_en_pos = 0

        elif posicion == 1:
            barras_en_pos += 1
            if abs(zi) < umbral_salida or barras_en_pos >= max_barras:
                salidas_largo[i] = True
                posicion = 0
                barras_en_pos = 0

        elif posicion == -1:
            barras_en_pos += 1
            if abs(zi) < umbral_salida or barras_en_pos >= max_barras:
                salidas_corto[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx, name="entradas_largo")
    salidas_largo = pd.Series(salidas_largo, index=idx, name="salidas_largo")
    entradas_corto = pd.Series(entradas_corto, index=idx, name="entradas_corto")
    salidas_corto = pd.Series(salidas_corto, index=idx, name="salidas_corto")

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto