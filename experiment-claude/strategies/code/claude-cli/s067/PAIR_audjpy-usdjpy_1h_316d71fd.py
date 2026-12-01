import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (20, 150, "int"),
    "umbral_stop": (3.0, 6.0, "float"),
}


def _spread_zscore(df_a, df_b, ventana):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = spread.rolling(window=ventana, min_periods=ventana).std()

    zscore = (spread - media) / desviacion

    ret_spread = spread.diff()
    vol_reciente = ret_spread.rolling(window=20, min_periods=20).std()
    vol_mediana = vol_reciente.rolling(window=ventana, min_periods=ventana).median()

    return spread, media, desviacion, zscore, vol_reciente, vol_mediana


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max, umbral_stop):
    spread, media, desviacion, zscore, vol_reciente, vol_mediana = _spread_zscore(
        df_a, df_b, ventana
    )

    regimen_ok = vol_reciente <= (3.0 * vol_mediana)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desviacion"] = desviacion
    out["zscore"] = zscore
    out["vol_reciente"] = vol_reciente
    out["vol_mediana"] = vol_mediana
    out["regimen_ok"] = regimen_ok
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max, umbral_stop):
    spread, media, desviacion, zscore, vol_reciente, vol_mediana = _spread_zscore(
        df_a, df_b, ventana
    )

    regimen_ok = (vol_reciente <= (3.0 * vol_mediana)).fillna(False)
    z_valido = zscore.notna()

    entradas_largo = (zscore < -umbral_z) & regimen_ok & z_valido
    entradas_corto = (zscore > umbral_z) & regimen_ok & z_valido

    # Garantiza exclusividad mutua en la misma barra
    entradas_largo = entradas_largo & (~entradas_corto)

    salida_reversion = (zscore.abs() < umbral_salida) & z_valido
    salida_stop = (zscore.abs() > umbral_stop) & z_valido

    # Contador de barras en posición para el límite de tiempo máximo (hold_max),
    # calculado por separado para cada lado, sin usar información futura.
    n = len(df_a.index)
    en_largo = False
    en_corto = False
    barras_en_largo = 0
    barras_en_corto = 0

    salidas_largo_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)
    entradas_largo_arr = entradas_largo.to_numpy()
    entradas_corto_arr = entradas_corto.to_numpy()
    salida_reversion_arr = salida_reversion.to_numpy()
    salida_stop_arr = salida_stop.to_numpy()

    for i in range(n):
        sal_l = False
        sal_c = False

        if en_largo:
            barras_en_largo += 1
            if salida_reversion_arr[i] or salida_stop_arr[i] or barras_en_largo >= hold_max:
                sal_l = True
                en_largo = False
                barras_en_largo = 0

        if en_corto:
            barras_en_corto += 1
            if salida_reversion_arr[i] or salida_stop_arr[i] or barras_en_corto >= hold_max:
                sal_c = True
                en_corto = False
                barras_en_corto = 0

        if not en_largo and not en_corto:
            if entradas_largo_arr[i]:
                en_largo = True
                barras_en_largo = 0
            elif entradas_corto_arr[i]:
                en_corto = True
                barras_en_corto = 0

        salidas_largo_arr[i] = sal_l
        salidas_corto_arr[i] = sal_c

    salidas_largo = pd.Series(salidas_largo_arr, index=df_a.index)
    salidas_corto = pd.Series(salidas_corto_arr, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto