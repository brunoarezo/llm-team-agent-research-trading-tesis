import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_win": (100, 600, "int"),
    "z_ent": (1.0, 3.5, "float"),
    "z_sal": (0.1, 1.5, "float"),
    "hold_bars": (20, 400, "int"),
}


def indicators(df_a, df_b, n_win, z_ent, z_sal, hold_bars):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b

    min_p = max(2, n_win // 3)
    media = spread.rolling(window=n_win, min_periods=min_p).mean()
    desv = spread.rolling(window=n_win, min_periods=min_p).std()

    z = (spread - media) / desv.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    return out


def generate_signals(df_a, df_b, n_win, z_ent, z_sal, hold_bars):
    ind = indicators(df_a, df_b, n_win, z_ent, z_sal, hold_bars)
    z = ind["z"]

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            barras_en_pos = barras_en_pos + 1 if posicion != 0 else 0
            continue

        if posicion == 0:
            if zi < -z_ent:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi > z_ent:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if zi > -z_sal or barras_en_pos >= hold_bars:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if zi < z_sal or barras_en_pos >= hold_bars:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto