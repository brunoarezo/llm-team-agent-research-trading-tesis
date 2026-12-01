import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_n": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "vol_pct": (0.3, 0.9, "float"),
    "hold_max": (10, 150, "int"),
}


def indicators(df_a, df_b, z_n, z_in, z_exit, vol_pct, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ratio = close_a / close_b
    media = ratio.rolling(z_n).mean()
    desv = ratio.rolling(z_n).std()
    z = (ratio - media) / desv

    ret_a = close_a.pct_change()
    vol_a = ret_a.rolling(z_n).std()
    # percentil histórico (solo pasado) del nivel de volatilidad actual
    vol_umbral = vol_a.expanding(min_periods=z_n).quantile(vol_pct)
    vol_contenida = vol_a < vol_umbral

    out = pd.DataFrame(index=df_a.index)
    out["ratio"] = ratio
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["vol_a"] = vol_a
    out["vol_umbral"] = vol_umbral
    out["vol_contenida"] = vol_contenida
    return out


def generate_signals(df_a, df_b, z_n, z_in, z_exit, vol_pct, hold_max):
    ind = indicators(df_a, df_b, z_n, z_in, z_exit, vol_pct, hold_max)
    z = ind["z"]
    vol_ok = ind["vol_contenida"].fillna(False)

    valido = z.notna() & vol_ok

    entradas_largo = valido & (z < -z_in)
    entradas_corto = valido & (z > z_in)

    # asegurar exclusividad (por construcción ya lo son, umbral positivo)
    entradas_largo = entradas_largo & ~entradas_corto

    cruce_medio = z.abs() < z_exit

    n = len(df_a)
    idx = df_a.index
    salidas_largo = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.values
    cruce_vals = cruce_medio.values
    entra_largo_vals = entradas_largo.values
    entra_corto_vals = entradas_corto.values

    salidas_largo_vals = np.zeros(n, dtype=bool)
    salidas_corto_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if posicion == 1:
            barras_en_pos += 1
            if bool(cruce_vals[i]) or barras_en_pos >= hold_max:
                salidas_largo_vals[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if bool(cruce_vals[i]) or barras_en_pos >= hold_max:
                salidas_corto_vals[i] = True
                posicion = 0
                barras_en_pos = 0

        if posicion == 0:
            if bool(entra_largo_vals[i]):
                posicion = 1
                barras_en_pos = 0
            elif bool(entra_corto_vals[i]):
                posicion = -1
                barras_en_pos = 0

    salidas_largo = pd.Series(salidas_largo_vals, index=idx)
    salidas_corto = pd.Series(salidas_corto_vals, index=idx)

    # las entradas efectivas son las originales; el motor gestiona el estado,
    # pero evitamos reentrar mientras ya se está en el estado emitiendo
    # solo la señal cruda de umbral (exclusiva por diseño)
    return entradas_largo, salidas_largo, entradas_corto, salidas_corto