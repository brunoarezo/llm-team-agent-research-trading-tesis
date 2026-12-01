import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (10, 120, "int"),
}


def _spread_zscore(df_a, df_b, ventana):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    s = log_a + log_b

    media = s.rolling(window=ventana, min_periods=ventana).mean()
    desv = s.rolling(window=ventana, min_periods=ventana).std()

    z = (s - media) / desv

    return s, media, desv, z


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max):
    s, media, desv, z = _spread_zscore(df_a, df_b, ventana)

    desv_p25 = desv.rolling(window=300, min_periods=ventana).quantile(0.25)
    desv_p90 = desv.rolling(window=300, min_periods=ventana).quantile(0.90)

    filtro_regimen = (desv >= desv_p25) & (desv <= desv_p90)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = s
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["desv_p25"] = desv_p25
    out["desv_p90"] = desv_p90
    out["filtro_regimen"] = filtro_regimen
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max)
    z = ind["z"]
    filtro_regimen = ind["filtro_regimen"].fillna(False)

    valido = z.notna() & filtro_regimen

    bruto_largo = valido & (z < -umbral_z)
    bruto_corto = valido & (z > umbral_z)
    bruto_exit = z.notna() & (z.abs() < umbral_salida)

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    idx = z.index
    for i in range(n):
        if posicion == 0:
            if bool(bruto_largo.iloc[i]):
                posicion = 1
                barras_en_pos = 0
                entradas_largo.iloc[i] = True
            elif bool(bruto_corto.iloc[i]):
                posicion = -1
                barras_en_pos = 0
                entradas_corto.iloc[i] = True
        else:
            barras_en_pos += 1
            salir_por_z = bool(bruto_exit.iloc[i])
            salir_por_tiempo = barras_en_pos >= hold_max
            if salir_por_z or salir_por_tiempo:
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto