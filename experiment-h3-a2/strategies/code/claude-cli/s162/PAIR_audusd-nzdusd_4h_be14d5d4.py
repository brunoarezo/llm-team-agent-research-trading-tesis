import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_win": (20, 200, "int"),
    "z_win_corta": (3, 20, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "ratio_pata": (1.2, 4.0, "float"),
    "hold_max": (5, 80, "int"),
}


def indicators(df_a, df_b, z_win, z_win_corta, z_entrada, ratio_pata, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    residuo = (log_a - log_b).reindex(df_a.index)

    media = residuo.rolling(window=z_win, min_periods=z_win).mean()
    desv = residuo.rolling(window=z_win, min_periods=z_win).std(ddof=0)
    z = (residuo - media) / desv.replace(0.0, np.nan)

    mov_a = log_a.diff(z_win_corta).abs()
    mov_b = log_b.diff(z_win_corta).abs()

    mov_a_safe = mov_a.replace(0.0, np.nan)
    mov_b_safe = mov_b.replace(0.0, np.nan)

    ratio_a_sobre_b = mov_a / mov_b_safe
    ratio_b_sobre_a = mov_b / mov_a_safe

    dislocacion_asimetrica = (ratio_a_sobre_b >= ratio_pata) | (ratio_b_sobre_a >= ratio_pata)

    out = pd.DataFrame(index=df_a.index)
    out["residuo"] = residuo
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["mov_a"] = mov_a
    out["mov_b"] = mov_b
    out["dislocacion_asimetrica"] = dislocacion_asimetrica.fillna(False)

    return out


def generate_signals(df_a, df_b, z_win, z_win_corta, z_entrada, ratio_pata, hold_max):
    ind = indicators(df_a, df_b, z_win, z_win_corta, z_entrada, ratio_pata, hold_max)
    z = ind["z"]
    asim = ind["dislocacion_asimetrica"]

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_valores = z.to_numpy()
    asim_valores = asim.to_numpy()

    posicion = 0  # 0 sin posicion, 1 largo spread, -1 corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_valores[i]
        asi = asim_valores[i]

        if math.isnan(zi):
            barras_en_posicion += 1 if posicion != 0 else 0
            continue

        if posicion == 0:
            if zi < -z_entrada and asi:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif zi > z_entrada and asi:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if abs(zi) < 1e-9 or zi >= 0 or barras_en_posicion >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if abs(zi) < 1e-9 or zi <= 0 or barras_en_posicion >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto