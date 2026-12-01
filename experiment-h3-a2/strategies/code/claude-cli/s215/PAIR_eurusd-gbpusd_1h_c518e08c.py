import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_n": (20, 120, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "deriva_n": (3, 30, "int"),
    "hold_max": (5, 100, "int"),
}


def indicators(df_a, df_b, z_n, z_entry, z_exit, deriva_n, hold_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a["close"].loc[idx]
    close_b = df_b["close"].loc[idx]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(window=z_n, min_periods=z_n).mean()
    desv = spread.rolling(window=z_n, min_periods=z_n).std(ddof=0)
    desv_safe = desv.replace(0.0, np.nan)
    z = (spread - media) / desv_safe

    # Valor de z hace `deriva_n` barras: usado para exigir que la dislocación
    # sea reciente (no una deriva ya establecida del ratio). Solo pasado.
    z_deriva = z.shift(deriva_n)

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desv": desv,
            "z": z,
            "z_deriva": z_deriva,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, z_n, z_entry, z_exit, deriva_n, hold_max):
    ind = indicators(df_a, df_b, z_n, z_entry, z_exit, deriva_n, hold_max)
    idx = ind.index
    z_vals = ind["z"].values
    zd_vals = ind["z_deriva"].values
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zv = z_vals[i]
        if np.isnan(zv):
            continue
        zdv = zd_vals[i]
        # Dislocación reciente: hace `deriva_n` barras el z-score estaba
        # todavía dentro de la banda de entrada (no era ya una tendencia).
        novedad = (not np.isnan(zdv)) and (abs(zdv) < z_entry)

        if position == 0:
            if zv < -z_entry and novedad:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif zv > z_entry and novedad:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            if position == 1:
                if abs(zv) < z_exit or bars_in_pos >= hold_max:
                    salidas_largo.iloc[i] = True
                    position = 0
                    bars_in_pos = 0
            else:  # position == -1
                if abs(zv) < z_exit or bars_in_pos >= hold_max:
                    salidas_corto.iloc[i] = True
                    position = 0
                    bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto