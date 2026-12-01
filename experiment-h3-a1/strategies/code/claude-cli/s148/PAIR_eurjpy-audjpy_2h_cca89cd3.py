import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "hold_max": (10, 100, "int"),
    "vol_mult": (0.8, 1.5, "float"),
}


def indicators(df_a, df_b, lookback, entry_z, exit_z, hold_max, vol_mult):
    close_a = df_a["close"]
    close_b = df_b["close"]

    r = np.log(close_a) - np.log(close_b)
    media = r.rolling(lookback, min_periods=lookback).mean()
    desv = r.rolling(lookback, min_periods=lookback).std()
    z = (r - media) / desv

    # Mediana de la desviación reciente sobre las últimas 4*lookback barras,
    # usando solo información pasada (sin lookahead).
    ventana_larga = 4 * lookback
    desv_mediana = desv.rolling(ventana_larga, min_periods=ventana_larga).median()

    out = pd.DataFrame(index=df_a.index)
    out["r"] = r
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["desv_mediana"] = desv_mediana
    out["desv_ok"] = desv > (desv_mediana * vol_mult)

    return out


def generate_signals(df_a, df_b, lookback, entry_z, exit_z, hold_max, vol_mult):
    ind = indicators(df_a, df_b, lookback, entry_z, exit_z, hold_max, vol_mult)
    z = ind["z"]
    desv_ok = ind["desv_ok"].fillna(False)

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    z_vals = z.to_numpy()
    ok_vals = desv_ok.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    entradas_largo_np = np.zeros(n, dtype=bool)
    salidas_largo_np = np.zeros(n, dtype=bool)
    entradas_corto_np = np.zeros(n, dtype=bool)
    salidas_corto_np = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z_vals[i]
        oki = ok_vals[i]

        if np.isnan(zi):
            continue

        if posicion == 0:
            if oki and zi < -entry_z:
                posicion = 1
                barras_en_pos = 0
                entradas_largo_np[i] = True
            elif oki and zi > entry_z:
                posicion = -1
                barras_en_pos = 0
                entradas_corto_np[i] = True
        elif posicion == 1:
            barras_en_pos += 1
            if abs(zi) < exit_z or barras_en_pos >= hold_max:
                salidas_largo_np[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if abs(zi) < exit_z or barras_en_pos >= hold_max:
                salidas_corto_np[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo_np, index=z.index)
    salidas_largo = pd.Series(salidas_largo_np, index=z.index)
    entradas_corto = pd.Series(entradas_corto_np, index=z.index)
    salidas_corto = pd.Series(salidas_corto_np, index=z.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto