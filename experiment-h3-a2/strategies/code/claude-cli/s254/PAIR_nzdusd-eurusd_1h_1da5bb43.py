import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desv.replace(0, np.nan)

    spread_retorno = spread.diff()

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["spread_retorno"] = spread_retorno
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max)
    z = ind["z"]
    spread_retorno = ind["spread_retorno"]

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    valido = z.notna() & spread_retorno.notna()

    cond_entrada_largo_raw = valido & (z < -umbral_entrada) & (spread_retorno > 0)
    cond_entrada_corto_raw = valido & (z > umbral_entrada) & (spread_retorno < 0)
    cond_salida_z = valido & (z.abs() < umbral_salida)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.values
    entrada_largo_vals = cond_entrada_largo_raw.values
    entrada_corto_vals = cond_entrada_corto_raw.values
    salida_z_vals = cond_salida_z.values

    out_entradas_largo = np.zeros(n, dtype=bool)
    out_salidas_largo = np.zeros(n, dtype=bool)
    out_entradas_corto = np.zeros(n, dtype=bool)
    out_salidas_corto = np.zeros(n, dtype=bool)

    for i in range(n):
        if not valido.iloc[i]:
            if posicion != 0:
                barras_en_pos += 1
            continue

        if posicion == 0:
            if entrada_largo_vals[i]:
                out_entradas_largo[i] = True
                posicion = 1
                barras_en_pos = 0
            elif entrada_corto_vals[i]:
                out_entradas_corto[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if salida_z_vals[i] or barras_en_pos >= hold_max:
                out_salidas_largo[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if salida_z_vals[i] or barras_en_pos >= hold_max:
                out_salidas_corto[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(out_entradas_largo, index=df_a.index)
    salidas_largo = pd.Series(out_salidas_largo, index=df_a.index)
    entradas_corto = pd.Series(out_entradas_corto, index=df_a.index)
    salidas_corto = pd.Series(out_salidas_corto, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto