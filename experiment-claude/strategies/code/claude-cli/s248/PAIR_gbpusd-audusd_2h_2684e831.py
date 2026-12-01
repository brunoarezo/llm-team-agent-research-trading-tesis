import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "zin": (1.0, 3.0, "float"),
    "zout": (0.0, 1.5, "float"),
    "k": (2, 20, "int"),
    "h": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, zin, zout, k, h):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a - log_b
    spread_mean = spread.rolling(window=ventana, min_periods=ventana).mean()
    spread_std = spread.rolling(window=ventana, min_periods=ventana).std()
    spread_std_safe = spread_std.replace(0.0, np.nan)
    z = (spread - spread_mean) / spread_std_safe

    cruce_abajo = (z < -zin) & (z.shift(1) >= -zin)
    cruce_arriba = (z > zin) & (z.shift(1) <= zin)
    reciente_abajo = cruce_abajo.rolling(window=k, min_periods=1).max().astype(bool)
    reciente_arriba = cruce_arriba.rolling(window=k, min_periods=1).max().astype(bool)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["z"] = z
    out["cruce_abajo"] = cruce_abajo
    out["cruce_arriba"] = cruce_arriba
    out["reciente_abajo"] = reciente_abajo
    out["reciente_arriba"] = reciente_arriba
    return out


def generate_signals(df_a, df_b, ventana, zin, zout, k, h):
    ind = indicators(df_a, df_b, ventana, zin, zout, k, h)
    z = ind["z"]
    idx = z.index
    n = len(idx)

    senal_barata = (z < -zin) & ind["reciente_abajo"]
    senal_cara = (z > zin) & ind["reciente_arriba"]

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    barata_vals = senal_barata.to_numpy()
    cara_vals = senal_cara.to_numpy()

    entradas_largo_vals = np.zeros(n, dtype=bool)
    salidas_largo_vals = np.zeros(n, dtype=bool)
    entradas_corto_vals = np.zeros(n, dtype=bool)
    salidas_corto_vals = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            continue

        if posicion == 0:
            if barata_vals[i]:
                entradas_largo_vals[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif cara_vals[i]:
                entradas_corto_vals[i] = True
                posicion = -1
                barras_en_posicion = 0

        elif posicion == 1:
            barras_en_posicion += 1
            if zi >= -zout or barras_en_posicion >= h:
                salidas_largo_vals[i] = True
                posicion = 0
                barras_en_posicion = 0

        elif posicion == -1:
            barras_en_posicion += 1
            if zi <= zout or barras_en_posicion >= h:
                salidas_corto_vals[i] = True
                posicion = 0
                barras_en_posicion = 0

    entradas_largo[:] = entradas_largo_vals
    salidas_largo[:] = salidas_largo_vals
    entradas_corto[:] = entradas_corto_vals
    salidas_corto[:] = salidas_corto_vals

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto