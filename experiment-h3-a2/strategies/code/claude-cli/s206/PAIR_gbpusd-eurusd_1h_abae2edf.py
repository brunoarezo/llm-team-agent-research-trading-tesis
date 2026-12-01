import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_n": (60, 400, "int"),
    "z_entrada": (1.2, 3.0, "float"),
    "z_salida": (0.1, 0.8, "float"),
    "comp_n": (20, 120, "int"),
    "hold_max": (20, 200, "int"),
}


def _spread(df_a, df_b):
    return np.log(df_a["close"]) - np.log(df_b["close"])


def indicators(df_a, df_b, z_n, z_entrada, z_salida, comp_n, hold_max):
    spread = _spread(df_a, df_b)

    media = spread.rolling(z_n, min_periods=z_n).mean()
    desv = spread.rolling(z_n, min_periods=z_n).std()
    z = (spread - media) / desv.replace(0, np.nan)

    # desviación estándar reciente del spread (compresión previa a la señal)
    desv_reciente = spread.rolling(comp_n, min_periods=comp_n).std()
    # mediana histórica expansiva de esa desviación reciente, usando solo el pasado
    # (shift(1) para no incluir la barra actual en su propia referencia)
    mediana_expansiva = desv_reciente.shift(1).expanding(min_periods=z_n).median()

    comprimido = desv_reciente < mediana_expansiva

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["desv_reciente"] = desv_reciente
    out["mediana_expansiva"] = mediana_expansiva
    out["comprimido"] = comprimido
    return out


def generate_signals(df_a, df_b, z_n, z_entrada, z_salida, comp_n, hold_max):
    ind = indicators(df_a, df_b, z_n, z_entrada, z_salida, comp_n, hold_max)
    z = ind["z"]
    comprimido = ind["comprimido"].fillna(False)

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    valido = z.notna()

    cond_entrada_largo = valido & comprimido & (z < -z_entrada)
    cond_entrada_corto = valido & comprimido & (z > z_entrada)

    # Estado interno: 0 = plano, 1 = largo spread, -1 = corto spread
    estado = 0
    barras_en_pos = 0

    z_vals = z.to_numpy()
    entrada_largo_vals = cond_entrada_largo.to_numpy()
    entrada_corto_vals = cond_entrada_corto.to_numpy()

    el = np.zeros(n, dtype=bool)
    sl = np.zeros(n, dtype=bool)
    ec = np.zeros(n, dtype=bool)
    sc = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z_vals[i]

        if estado == 0:
            if entrada_largo_vals[i]:
                el[i] = True
                estado = 1
                barras_en_pos = 0
            elif entrada_corto_vals[i]:
                ec[i] = True
                estado = -1
                barras_en_pos = 0
        elif estado == 1:
            barras_en_pos += 1
            salir = False
            if not np.isnan(zi) and zi >= -z_salida:
                salir = True
            elif barras_en_pos >= hold_max:
                salir = True
            if salir:
                sl[i] = True
                estado = 0
                barras_en_pos = 0
        elif estado == -1:
            barras_en_pos += 1
            salir = False
            if not np.isnan(zi) and zi <= z_salida:
                salir = True
            elif barras_en_pos >= hold_max:
                salir = True
            if salir:
                sc[i] = True
                estado = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(el, index=z.index)
    salidas_largo = pd.Series(sl, index=z.index)
    entradas_corto = pd.Series(ec, index=z.index)
    salidas_corto = pd.Series(sc, index=z.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto