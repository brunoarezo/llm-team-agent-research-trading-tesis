import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "barras_disloc": (1, 10, "int"),
    "umbral_stop": (3.0, 6.0, "float"),
    "max_permanencia": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, barras_disloc, umbral_stop, max_permanencia):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desv.replace(0.0, np.nan)

    # velocidad de la dislocación: variación del z-score en las últimas barras_disloc barras
    z_delta = z - z.shift(barras_disloc)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["z_delta"] = z_delta

    return out


def generate_signals(df_a, df_b, ventana, umbral_z, barras_disloc, umbral_stop, max_permanencia):
    ind = indicators(df_a, df_b, ventana, umbral_z, barras_disloc, umbral_stop, max_permanencia)
    z = ind["z"]
    z_delta = ind["z_delta"]

    n = len(z)
    idx = z.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    valido = z.notna() & z_delta.notna()

    # condiciones crudas de entrada: dislocación reciente y suficientemente rápida,
    # no una deriva lenta acumulada.
    cond_barato = valido & (z < -umbral_z) & (z_delta.abs() >= umbral_z * 0.5)
    cond_caro = valido & (z > umbral_z) & (z_delta.abs() >= umbral_z * 0.5)

    z_vals = z.values
    cond_barato_vals = cond_barato.values
    cond_caro_vals = cond_caro.values

    entradas_largo_vals = np.zeros(n, dtype=bool)
    salidas_largo_vals = np.zeros(n, dtype=bool)
    entradas_corto_vals = np.zeros(n, dtype=bool)
    salidas_corto_vals = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if posicion == 0:
            if cond_barato_vals[i]:
                entradas_largo_vals[i] = True
                posicion = 1
                barras_en_pos = 0
            elif cond_caro_vals[i]:
                entradas_corto_vals[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            salir = False
            if not np.isnan(zi):
                if zi >= 0.0:
                    salir = True
                elif zi <= -umbral_stop:
                    salir = True
            if barras_en_pos >= max_permanencia:
                salir = True
            if salir:
                salidas_largo_vals[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            salir = False
            if not np.isnan(zi):
                if zi <= 0.0:
                    salir = True
                elif zi >= umbral_stop:
                    salir = True
            if barras_en_pos >= max_permanencia:
                salir = True
            if salir:
                salidas_corto_vals[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo_vals, index=idx)
    salidas_largo = pd.Series(salidas_largo_vals, index=idx)
    entradas_corto = pd.Series(entradas_corto_vals, index=idx)
    salidas_corto = pd.Series(salidas_corto_vals, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto