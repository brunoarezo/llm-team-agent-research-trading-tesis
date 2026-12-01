import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "piso_vol": (0.3, 1.2, "float"),
    "hold_max": (10, 120, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, piso_vol, hold_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    log_spread = np.log(close_a) - np.log(close_b)
    media = log_spread.rolling(ventana, min_periods=ventana).mean()
    desv = log_spread.rolling(ventana, min_periods=ventana).std()

    z = (log_spread - media) / desv

    mediana_desv = desv.rolling(500, min_periods=100).median()
    desv_ok = desv >= (piso_vol * mediana_desv)

    out = pd.DataFrame(index=idx)
    out["log_spread"] = log_spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["mediana_desv"] = mediana_desv
    out["desv_ok"] = desv_ok

    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, piso_vol, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, piso_vol, hold_max)

    z = ind["z"]
    desv_ok = ind["desv_ok"].fillna(False)
    valido = z.notna() & desv_ok

    n = len(z)
    entradas_largo = pd.Series(False, index=ind.index)
    salidas_largo = pd.Series(False, index=ind.index)
    entradas_corto = pd.Series(False, index=ind.index)
    salidas_corto = pd.Series(False, index=ind.index)

    z_vals = z.values
    valido_vals = valido.values

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]
        vi = valido_vals[i]

        if posicion == 0:
            if vi:
                if zi <= -umbral_entrada:
                    entradas_largo.iloc[i] = True
                    posicion = 1
                    barras_en_posicion = 0
                elif zi >= umbral_entrada:
                    entradas_corto.iloc[i] = True
                    posicion = -1
                    barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            convergio = (not np.isnan(zi)) and (abs(zi) <= umbral_salida)
            agotado = barras_en_posicion >= hold_max
            if convergio or agotado:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            convergio = (not np.isnan(zi)) and (abs(zi) <= umbral_salida)
            agotado = barras_en_posicion >= hold_max
            if convergio or agotado:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto