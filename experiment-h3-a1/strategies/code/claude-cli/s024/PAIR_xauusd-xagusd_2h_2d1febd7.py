import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "umbral_riesgo": (2.5, 5.0, "float"),
    "max_barras": (10, 120, "int"),
}


def _overlap_mask(index):
    # Solape Londres-Nueva York, aproximadamente 13:00-17:00 UTC.
    horas = index.hour
    return (horas >= 13) & (horas < 17)


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_riesgo, max_barras):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = log_a - log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desviacion
    z = z.replace([np.inf, -np.inf], np.nan)

    en_solape = pd.Series(_overlap_mask(spread.index), index=spread.index)

    out = pd.DataFrame(index=spread.index)
    out["spread"] = spread
    out["media"] = media
    out["desviacion"] = desviacion
    out["z"] = z
    out["en_solape"] = en_solape
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_riesgo, max_barras):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_riesgo, max_barras)
    z = ind["z"]
    en_solape = ind["en_solape"]

    z_valido = z.notna()

    entradas_largo = (z < -umbral_entrada) & en_solape & z_valido
    entradas_corto = (z > umbral_entrada) & en_solape & z_valido

    # Exclusividad por construcción: no pueden darse a la vez porque
    # z no puede ser simultáneamente < -umbral_entrada y > umbral_entrada.

    salidas_por_reversion = z.abs() <= umbral_salida
    salidas_por_riesgo = z.abs() > umbral_riesgo

    # El corte por tiempo (max_barras) se aplica de forma simétrica a ambas
    # direcciones contando barras desde la última entrada válida de cada lado.
    n = len(z)
    barras_desde_entrada_largo = np.full(n, np.nan)
    barras_desde_entrada_corto = np.full(n, np.nan)

    contador_largo = np.nan
    contador_corto = np.nan
    entradas_largo_arr = entradas_largo.to_numpy()
    entradas_corto_arr = entradas_corto.to_numpy()

    for i in range(n):
        if entradas_largo_arr[i]:
            contador_largo = 0
        elif contador_largo is not None and not np.isnan(contador_largo):
            contador_largo += 1
        barras_desde_entrada_largo[i] = contador_largo if contador_largo is not None else np.nan

        if entradas_corto_arr[i]:
            contador_corto = 0
        elif contador_corto is not None and not np.isnan(contador_corto):
            contador_corto += 1
        barras_desde_entrada_corto[i] = contador_corto if contador_corto is not None else np.nan

    corte_tiempo_largo = pd.Series(barras_desde_entrada_largo >= max_barras, index=z.index)
    corte_tiempo_corto = pd.Series(barras_desde_entrada_corto >= max_barras, index=z.index)

    salidas_largo = (salidas_por_reversion | salidas_por_riesgo | corte_tiempo_largo) & z_valido
    salidas_corto = (salidas_por_reversion | salidas_por_riesgo | corte_tiempo_corto) & z_valido

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto