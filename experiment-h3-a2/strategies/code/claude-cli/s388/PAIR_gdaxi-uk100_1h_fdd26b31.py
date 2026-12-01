import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
}

def indicators(df_a, df_b, ventana, umbral_z):
    close_a = df_a["close"]
    close_b = df_b["close"]

    idx = close_a.index.intersection(close_b.index)
    close_a = close_a.reindex(idx).sort_index()
    close_b = close_b.reindex(idx).sort_index()

    log_spread = np.log(close_a) - np.log(close_b)

    media = log_spread.rolling(window=ventana, min_periods=ventana).mean()
    desvio = log_spread.rolling(window=ventana, min_periods=ventana).std()

    zscore = (log_spread - media) / desvio.replace(0, np.nan)

    desvio_mediana = desvio.rolling(window=500, min_periods=ventana).median()

    out = pd.DataFrame(index=idx)
    out["log_spread"] = log_spread
    out["media"] = media
    out["desvio"] = desvio
    out["zscore"] = zscore
    out["desvio_mediana"] = desvio_mediana

    return out


def generate_signals(df_a, df_b, ventana, umbral_z):
    ind = indicators(df_a, df_b, ventana, umbral_z)

    zscore = ind["zscore"]
    desvio = ind["desvio"]
    desvio_mediana = ind["desvio_mediana"]

    z_salida = 0.1 * umbral_z
    hold_max = ventana * 3

    filtro_volatilidad = desvio > desvio_mediana

    cond_barato = (zscore < -umbral_z) & filtro_volatilidad
    cond_caro = (zscore > umbral_z) & filtro_volatilidad

    entradas_largo = cond_barato & ~cond_caro
    entradas_corto = cond_caro & ~cond_barato

    n = len(zscore)
    salidas_largo = pd.Series(False, index=zscore.index)
    salidas_corto = pd.Series(False, index=zscore.index)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    z_values = zscore.values
    idx = zscore.index
    entradas_largo_values = entradas_largo.values
    entradas_corto_values = entradas_corto.values
    salidas_largo_values = np.zeros(n, dtype=bool)
    salidas_corto_values = np.zeros(n, dtype=bool)

    for i in range(n):
        z = z_values[i]

        if en_largo:
            barras_en_pos += 1
            z_valido = not np.isnan(z)
            cierre_por_z = z_valido and (z >= -z_salida)
            cierre_por_tiempo = barras_en_pos >= hold_max
            if cierre_por_z or cierre_por_tiempo:
                salidas_largo_values[i] = True
                en_largo = False
                barras_en_pos = 0

        elif en_corto:
            barras_en_pos += 1
            z_valido = not np.isnan(z)
            cierre_por_z = z_valido and (z <= z_salida)
            cierre_por_tiempo = barras_en_pos >= hold_max
            if cierre_por_z or cierre_por_tiempo:
                salidas_corto_values[i] = True
                en_corto = False
                barras_en_pos = 0

        if not en_largo and not en_corto:
            if entradas_largo_values[i]:
                en_largo = True
                barras_en_pos = 0
            elif entradas_corto_values[i]:
                en_corto = True
                barras_en_pos = 0

    salidas_largo = pd.Series(salidas_largo_values, index=idx)
    salidas_corto = pd.Series(salidas_corto_values, index=idx)

    entradas_largo = entradas_largo & ~entradas_corto
    entradas_corto = entradas_corto & ~entradas_largo

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto