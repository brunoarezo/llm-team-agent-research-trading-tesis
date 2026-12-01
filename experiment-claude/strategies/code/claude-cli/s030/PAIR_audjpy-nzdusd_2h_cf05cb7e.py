import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "barras_max": (20, 120, "int"),
    "corr_min": (0.0, 0.6, "float"),
}


def _spread_normalizado(df_a, df_b, ventana):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    ret_a = log_a - log_a.shift(ventana)
    ret_b = log_b - log_b.shift(ventana)
    spread = ret_a - ret_b
    return spread, log_a, log_b


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, barras_max, corr_min):
    spread, log_a, log_b = _spread_normalizado(df_a, df_b, ventana)

    media = spread.rolling(ventana, min_periods=ventana).mean()
    desv = spread.rolling(ventana, min_periods=ventana).std()
    z = (spread - media) / desv.replace(0, np.nan)

    ret_a_1 = log_a.diff()
    ret_b_1 = log_b.diff()
    corr = ret_a_1.rolling(ventana, min_periods=ventana).corr(ret_b_1)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media_spread"] = media
    out["desv_spread"] = desv
    out["zscore"] = z
    out["correlacion"] = corr
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, barras_max, corr_min):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, barras_max, corr_min)
    z = ind["zscore"]
    corr = ind["correlacion"]

    valido = z.notna() & corr.notna()
    corr_ok = corr > corr_min

    entradas_largo = valido & corr_ok & (z < -umbral_z)
    entradas_corto = valido & corr_ok & (z > umbral_z)

    # Nunca simultáneas por construcción (umbrales opuestos y excluyentes)
    entradas_largo = entradas_largo & ~entradas_corto
    entradas_corto = entradas_corto & ~entradas_largo

    salida_reversion = z.abs() < umbral_salida
    salida_ruptura = z.abs() > 3.5

    # Salida por tiempo: contamos barras transcurridas desde la última entrada
    # de cada lado, sin usar información futura, mediante un bucle controlado
    # solo por datos pasados/actuales.
    n = len(df_a)
    idx = df_a.index

    salidas_largo = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    en_largo = False
    en_corto = False
    barras_en_largo = 0
    barras_en_corto = 0

    entradas_largo_arr = entradas_largo.to_numpy()
    entradas_corto_arr = entradas_corto.to_numpy()
    salida_reversion_arr = salida_reversion.fillna(False).to_numpy()
    salida_ruptura_arr = salida_ruptura.fillna(False).to_numpy()
    valido_arr = valido.to_numpy()

    sal_largo_arr = np.zeros(n, dtype=bool)
    sal_corto_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_largo:
            barras_en_largo += 1
            cerrar = (
                salida_reversion_arr[i]
                or salida_ruptura_arr[i]
                or barras_en_largo >= barras_max
                or not valido_arr[i]
            )
            if cerrar:
                sal_largo_arr[i] = True
                en_largo = False
                barras_en_largo = 0

        if en_corto:
            barras_en_corto += 1
            cerrar = (
                salida_reversion_arr[i]
                or salida_ruptura_arr[i]
                or barras_en_corto >= barras_max
                or not valido_arr[i]
            )
            if cerrar:
                sal_corto_arr[i] = True
                en_corto = False
                barras_en_corto = 0

        if not en_largo and not en_corto:
            if entradas_largo_arr[i]:
                en_largo = True
                barras_en_largo = 0
            elif entradas_corto_arr[i]:
                en_corto = True
                barras_en_corto = 0

    salidas_largo = pd.Series(sal_largo_arr, index=idx)
    salidas_corto = pd.Series(sal_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto