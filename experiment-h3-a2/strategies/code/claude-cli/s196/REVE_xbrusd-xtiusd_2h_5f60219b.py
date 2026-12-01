import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (30, 150, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.0, 1.5, "float"),
    "hold_max": (5, 60, "int"),
    "shock_k": (0.2, 2.0, "float"),
}


def indicators(df_a, df_b, ventana, z_entry, z_exit, hold_max, shock_k):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = log_a - log_b

    v = int(ventana)
    media = spread.rolling(window=v, min_periods=v).mean()
    desv = spread.rolling(window=v, min_periods=v).std()
    z = (spread - media) / desv

    salto = (spread - spread.shift(1)).abs()
    filtro_shock = salto > (shock_k * desv)

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desv": desv,
            "z": z,
            "salto": salto,
            "filtro_shock": filtro_shock,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana, z_entry, z_exit, hold_max, shock_k):
    ind = indicators(df_a, df_b, ventana, z_entry, z_exit, hold_max, shock_k)
    idx = ind.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z = ind["z"]
    filtro = ind["filtro_shock"]
    hold_max_int = int(round(hold_max))

    posicion = 0  # 0 sin posicion, 1 largo del spread, -1 corto del spread
    barras_en_pos = 0

    for i in range(n):
        zi = z.iloc[i]
        fi = filtro.iloc[i]

        if pd.isna(zi) or pd.isna(fi):
            continue

        if posicion == 0:
            if bool(fi) and zi <= -z_entry:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif bool(fi) and zi >= z_entry:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0

        elif posicion == 1:
            barras_en_pos += 1
            if abs(zi) <= z_exit or barras_en_pos >= hold_max_int:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

        elif posicion == -1:
            barras_en_pos += 1
            if abs(zi) <= z_exit or barras_en_pos >= hold_max_int:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto