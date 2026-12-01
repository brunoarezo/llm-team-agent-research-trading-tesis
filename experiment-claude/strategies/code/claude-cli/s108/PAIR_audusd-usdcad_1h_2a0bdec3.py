import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "ventana_pendiente": (5, 40, "int"),
    "pendiente_max": (0.00005, 0.002, "float"),
    "hold_max": (10, 300, "int"),
}


def _spread(df_a, df_b):
    # s = log(audusd) + log(usdcad) -> equivalente a log(audusd) - log(1/usdcad)
    return np.log(df_a["close"]) + np.log(df_b["close"])


def indicators(df_a, df_b, ventana, umbral_z, ventana_pendiente, pendiente_max, hold_max):
    s = _spread(df_a, df_b)

    media = s.rolling(window=ventana, min_periods=ventana).mean()
    desv = s.rolling(window=ventana, min_periods=ventana).std(ddof=0)

    zscore = (s - media) / desv.replace(0, np.nan)

    # Pendiente de la media en las últimas P barras, normalizada por la propia
    # desviación para que el umbral sea comparable entre regímenes de volatilidad.
    pendiente = (media - media.shift(ventana_pendiente)) / ventana_pendiente
    pendiente_norm = (pendiente / desv.replace(0, np.nan)).abs()

    out = pd.DataFrame(index=s.index)
    out["spread"] = s
    out["media"] = media
    out["desv"] = desv
    out["zscore"] = zscore
    out["pendiente_norm"] = pendiente_norm

    return out


def generate_signals(df_a, df_b, ventana, umbral_z, ventana_pendiente, pendiente_max, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, ventana_pendiente, pendiente_max, hold_max)

    zscore = ind["zscore"]
    pendiente_norm = ind["pendiente_norm"]

    valido = zscore.notna() & pendiente_norm.notna()
    plano = pendiente_norm <= pendiente_max

    barato = valido & plano & (zscore <= -umbral_z)
    caro = valido & plano & (zscore >= umbral_z)

    n = len(zscore)
    entradas_largo = pd.Series(False, index=zscore.index)
    entradas_corto = pd.Series(False, index=zscore.index)
    salidas_largo = pd.Series(False, index=zscore.index)
    salidas_corto = pd.Series(False, index=zscore.index)

    k_stop = umbral_z * 2.0

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = zscore.to_numpy()
    barato_vals = barato.to_numpy()
    caro_vals = caro.to_numpy()
    valido_vals = valido.to_numpy()

    for i in range(n):
        z = z_vals[i]
        es_valido = valido_vals[i]

        if posicion == 0:
            if barato_vals[i]:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif caro_vals[i]:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            salir = False

            if es_valido:
                if posicion == 1 and z >= 0:
                    salir = True
                elif posicion == -1 and z <= 0:
                    salir = True
                elif posicion == 1 and z <= -k_stop:
                    salir = True
                elif posicion == -1 and z >= k_stop:
                    salir = True

            if not salir and barras_en_pos >= hold_max:
                salir = True

            if salir:
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto