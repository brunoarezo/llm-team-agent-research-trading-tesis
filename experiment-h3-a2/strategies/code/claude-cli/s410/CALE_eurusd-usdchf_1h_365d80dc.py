import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vent_z": (20, 220, "int"),
    "umbral_z": (1.0, 3.5, "float"),
    "vent_ancla": (100, 900, "int"),
    "hold_bars": (4, 60, "int"),
}


def _common(df_a, df_b):
    idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[idx]
    b = df_b.loc[idx]
    return a, b, idx


def indicators(df_a, df_b, vent_z, umbral_z, vent_ancla, hold_bars):
    a, b, idx = _common(df_a, df_b)

    spread = np.log(a["close"]) + np.log(b["close"])

    media = spread.rolling(window=vent_z, min_periods=vent_z).mean()
    desv = spread.rolling(window=vent_z, min_periods=vent_z).std(ddof=0)
    desv_safe = desv.replace(0.0, np.nan)
    z = (spread - media) / desv_safe

    minimo_ancla = spread.rolling(window=vent_ancla, min_periods=vent_ancla).min()
    margen = 0.5 * desv_safe
    margen = margen.fillna(0.0)
    distancia_al_minimo = spread - minimo_ancla
    dentro_de_banda = distancia_al_minimo > margen

    out = pd.DataFrame(index=idx)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["minimo_ancla"] = minimo_ancla
    out["distancia_al_minimo"] = distancia_al_minimo
    out["dentro_de_banda"] = dentro_de_banda
    return out


def generate_signals(df_a, df_b, vent_z, umbral_z, vent_ancla, hold_bars):
    ind = indicators(df_a, df_b, vent_z, umbral_z, vent_ancla, hold_bars)
    z = ind["z"]
    dentro_de_banda = ind["dentro_de_banda"].fillna(False)

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    z_vals = z.to_numpy()
    banda_vals = dentro_de_banda.to_numpy()

    pos = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        banda_i = banda_vals[i]

        if math.isnan(zi):
            if pos == 1:
                salidas_largo.iloc[i] = False
            elif pos == -1:
                salidas_corto.iloc[i] = False
            if pos != 0:
                barras_en_pos += 1
            continue

        if pos == 0:
            if zi < -umbral_z and banda_i:
                entradas_largo.iloc[i] = True
                pos = 1
                barras_en_pos = 0
            elif zi > umbral_z and banda_i:
                entradas_corto.iloc[i] = True
                pos = -1
                barras_en_pos = 0
        elif pos == 1:
            barras_en_pos += 1
            salir = False
            if zi >= 0.0:
                salir = True
            elif barras_en_pos >= hold_bars:
                salir = True
            elif zi < -2.0 * umbral_z:
                salir = True
            if salir:
                salidas_largo.iloc[i] = True
                pos = 0
                barras_en_pos = 0
        elif pos == -1:
            barras_en_pos += 1
            salir = False
            if zi <= 0.0:
                salir = True
            elif barras_en_pos >= hold_bars:
                salir = True
            elif zi > 2.0 * umbral_z:
                salir = True
            if salir:
                salidas_corto.iloc[i] = True
                pos = 0
                barras_en_pos = 0

    entradas_largo = entradas_largo.fillna(False) & ~entradas_corto.fillna(False)
    entradas_corto = entradas_corto.fillna(False) & ~entradas_largo.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto