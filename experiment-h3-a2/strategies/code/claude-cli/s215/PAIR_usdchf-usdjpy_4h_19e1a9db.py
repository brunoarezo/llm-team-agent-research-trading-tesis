import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_z": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "hold_max": (5, 60, "int"),
    "vol_pct_max": (0.70, 0.95, "float"),
}


def indicators(df_a, df_b, n_z, z_entrada, z_salida, hold_max, vol_pct_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(n_z, min_periods=n_z).mean()
    desv = spread.rolling(n_z, min_periods=n_z).std()
    z = (spread - media) / desv

    ventana_percentil = n_z * 3
    rank_desv = desv.rolling(ventana_percentil, min_periods=ventana_percentil).apply(
        lambda x: (x[-1] >= x).mean(), raw=True
    )

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["rank_desv"] = rank_desv
    return out


def generate_signals(df_a, df_b, n_z, z_entrada, z_salida, hold_max, vol_pct_max):
    ind = indicators(df_a, df_b, n_z, z_entrada, z_salida, hold_max, vol_pct_max)
    z = ind["z"]
    rank_desv = ind["rank_desv"]

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    valido = z.notna() & rank_desv.notna()
    no_dislocado = rank_desv < vol_pct_max

    posicion = 0  # 0 = plana, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.values
    valido_vals = valido.values
    no_dislocado_vals = no_dislocado.values

    for i in range(n):
        if not valido_vals[i]:
            continue

        zi = z_vals[i]

        if posicion == 0:
            if no_dislocado_vals[i] and zi < -z_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif no_dislocado_vals[i] and zi > z_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if abs(zi) < z_salida or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if abs(zi) < z_salida or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto