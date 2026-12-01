import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k": (2, 12, "int"),
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "hold_max": (4, 48, "int"),
}


def indicators(df_a, df_b, k, ventana, umbral_z, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b
    spread_change = spread - spread.shift(k)

    std_change = spread_change.rolling(ventana).std()

    dolar_impulso = (log_a - log_a.shift(k)).abs()
    dolar_impulso_mediana = dolar_impulso.rolling(ventana).median()

    z_umbral_superior = umbral_z * std_change
    z_umbral_inferior = -umbral_z * std_change

    out = pd.DataFrame(index=df_a.index)
    out["log_spread"] = spread
    out["spread_change_k"] = spread_change
    out["std_spread_change"] = std_change
    out["umbral_superior"] = z_umbral_superior
    out["umbral_inferior"] = z_umbral_inferior
    out["dolar_impulso"] = dolar_impulso
    out["dolar_impulso_mediana"] = dolar_impulso_mediana
    return out


def generate_signals(df_a, df_b, k, ventana, umbral_z, hold_max):
    ind = indicators(df_a, df_b, k, ventana, umbral_z, hold_max)

    spread_change = ind["spread_change_k"]
    umbral_superior = ind["umbral_superior"]
    umbral_inferior = ind["umbral_inferior"]
    impulso = ind["dolar_impulso"]
    impulso_mediana = ind["dolar_impulso_mediana"]

    valido = spread_change.notna() & umbral_superior.notna() & impulso_mediana.notna()

    filtro_impulso = impulso > impulso_mediana

    spread_barato = (spread_change < umbral_inferior) & filtro_impulso & valido
    spread_caro = (spread_change > umbral_superior) & filtro_impulso & valido

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    spread_change_vals = spread_change.values
    spread_barato_vals = spread_barato.values
    spread_caro_vals = spread_caro.values

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        sc = spread_change_vals[i]
        cruzo_cero = False
        if i > 0 and not np.isnan(sc):
            sc_prev = spread_change_vals[i - 1]
            if not np.isnan(sc_prev):
                if posicion == 1 and (sc_prev < 0) and (sc >= 0):
                    cruzo_cero = True
                elif posicion == -1 and (sc_prev > 0) and (sc <= 0):
                    cruzo_cero = True

        if posicion != 0:
            barras_en_pos += 1
            if cruzo_cero or barras_en_pos >= hold_max:
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

        if posicion == 0:
            if spread_barato_vals[i]:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif spread_caro_vals[i]:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto