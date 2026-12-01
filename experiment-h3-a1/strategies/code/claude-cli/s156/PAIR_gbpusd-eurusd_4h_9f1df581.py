import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z_entrada": (1.0, 3.0, "float"),
    "umbral_z_salida": (0.1, 1.0, "float"),
    "barras_dislocacion": (2, 20, "int"),
    "barras_max_espera": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida,
               barras_dislocacion, barras_max_espera):
    close_a = df_a["close"]
    close_b = df_b["close"]

    idx = close_a.index.intersection(close_b.index)
    close_a = close_a.reindex(idx)
    close_b = close_b.reindex(idx)

    log_spread = np.log(close_a) - np.log(close_b)

    media = log_spread.rolling(window=ventana, min_periods=ventana).mean()
    desvio = log_spread.rolling(window=ventana, min_periods=ventana).std()

    z = (log_spread - media) / desvio.replace(0, np.nan)

    # magnitud del cambio del z-score en las ultimas barras_dislocacion barras:
    # confirma que la desviacion se formo recientemente y no es un nivel
    # arrastrado desde hace mucho tiempo.
    variacion_reciente = z.diff(barras_dislocacion).abs()

    df = pd.DataFrame(index=idx)
    df["log_spread"] = log_spread
    df["media"] = media
    df["desvio"] = desvio
    df["z"] = z
    df["variacion_reciente"] = variacion_reciente

    return df


def generate_signals(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida,
                      barras_dislocacion, barras_max_espera):
    ind = indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida,
                      barras_dislocacion, barras_max_espera)

    z = ind["z"]
    variacion_reciente = ind["variacion_reciente"]

    idx = z.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    # Usamos solo datos ya cerrados: la barra previa (shift(1)) determina la
    # senal evaluada en la barra actual, evitando cualquier informacion futura.
    z_prev = z.shift(1)
    var_prev = variacion_reciente.shift(1)

    z_arr = z_prev.to_numpy()
    var_arr = var_prev.to_numpy()

    valid = ~np.isnan(z_arr) & ~np.isnan(var_arr)

    cond_dislocacion = valid & (var_arr >= umbral_z_entrada * 0)  # placeholder, se reemplaza abajo

    # condicion real de dislocacion reciente: la variacion de z en las ultimas
    # barras_dislocacion barras debe ser al menos tan grande como el propio
    # nivel de entrada exigido (evita anclarse a una media no estacionaria)
    cond_dislocacion = valid & (var_arr >= umbral_z_entrada)

    entrada_largo_raw = valid & cond_dislocacion & (z_arr <= -umbral_z_entrada)
    entrada_corto_raw = valid & cond_dislocacion & (z_arr >= umbral_z_entrada)
    salida_por_reversion = valid & (np.abs(z_arr) <= umbral_z_salida)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not valid[i]:
            # sin datos validos, mantenemos el estado y contamos tiempo si hay posicion
            if en_largo or en_corto:
                barras_en_pos += 1
                if barras_en_pos >= barras_max_espera:
                    if en_largo:
                        salidas_largo_arr[i] = True
                    else:
                        salidas_corto_arr[i] = True
                    en_largo = False
                    en_corto = False
                    barras_en_pos = 0
            continue

        salir_por_tiempo = False
        if en_largo or en_corto:
            barras_en_pos += 1
            if barras_en_pos >= barras_max_espera:
                salir_por_tiempo = True

        if en_largo:
            # el giro directo hacia el lado corto se trata como salida en esta
            # misma barra, antes de considerar abrir la contraria
            if salida_por_reversion[i] or entrada_corto_raw[i] or salir_por_tiempo:
                salidas_largo_arr[i] = True
                en_largo = False
                barras_en_pos = 0
                # si el giro es fuerte hacia el otro lado, se abre la contraria
                # en la MISMA barra en que se cierra, evitando perder el giro
                if entrada_corto_raw[i] and not salida_por_reversion[i]:
                    entradas_corto_arr[i] = True
                    en_corto = True
                    barras_en_pos = 0
        elif en_corto:
            if salida_por_reversion[i] or entrada_largo_raw[i] or salir_por_tiempo:
                salidas_corto_arr[i] = True
                en_corto = False
                barras_en_pos = 0
                if entrada_largo_raw[i] and not salida_por_reversion[i]:
                    entradas_largo_arr[i] = True
                    en_largo = True
                    barras_en_pos = 0
        else:
            if entrada_largo_raw[i] and not entrada_corto_raw[i]:
                entradas_largo_arr[i] = True
                en_largo = True
                barras_en_pos = 0
            elif entrada_corto_raw[i] and not entrada_largo_raw[i]:
                entradas_corto_arr[i] = True
                en_corto = True
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=idx)
    salidas_largo = pd.Series(salidas_largo_arr, index=idx)
    entradas_corto = pd.Series(entradas_corto_arr, index=idx)
    salidas_corto = pd.Series(salidas_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto