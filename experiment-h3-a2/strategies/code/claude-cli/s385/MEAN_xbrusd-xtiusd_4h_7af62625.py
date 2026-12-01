import numpy as np
import pandas as pd

PARAM_SPACE = {
    "z_win": (10, 60, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.0, "float"),
    "disp_mult": (0.8, 1.5, "float"),
    "hold_max": (5, 60, "int"),
}


def _common(df_a, df_b):
    idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[idx, "close"].astype(float)
    b = df_b.loc[idx, "close"].astype(float)
    return idx, a, b


def indicators(df_a, df_b, z_win, z_in, z_out, disp_mult, hold_max):
    idx, a, b = _common(df_a, df_b)

    spread = np.log(a) - np.log(b)
    media = spread.rolling(z_win, min_periods=z_win).mean()
    desv = spread.rolling(z_win, min_periods=z_win).std(ddof=0)
    z = (spread - media) / desv

    win_largo = 4 * z_win
    desv_larga = spread.rolling(win_largo, min_periods=win_largo).std(ddof=0)
    regimen_ok = desv < (disp_mult * desv_larga)

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desv": desv,
            "z": z,
            "desv_larga": desv_larga,
            "regimen_ok": regimen_ok,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, z_win, z_in, z_out, disp_mult, hold_max):
    idx, a, b = _common(df_a, df_b)
    ind = indicators(df_a, df_b, z_win, z_in, z_out, disp_mult, hold_max)

    z = ind["z"]
    regimen_ok = ind["regimen_ok"]

    valido = z.notna() & regimen_ok.notna()

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    cond_entra_largo = valido & regimen_ok & (z < -z_in)
    cond_entra_corto = valido & regimen_ok & (z > z_in)
    cond_sale = z.notna() & (z.abs() < z_out)

    entradas_largo = entradas_largo | cond_entra_largo
    entradas_corto = entradas_corto | cond_entra_corto

    # simulación secuencial de la posición para aplicar hold_max y salidas por |z|<z_out,
    # manteniendo exclusividad entre las cuatro señales.
    pos = 0  # 0: plano, 1: largo spread, -1: corto spread
    barras_en_pos = 0

    salidas_largo_arr = np.zeros(len(idx), dtype=bool)
    salidas_corto_arr = np.zeros(len(idx), dtype=bool)
    entradas_largo_arr = cond_entra_largo.to_numpy().copy()
    entradas_corto_arr = cond_entra_corto.to_numpy().copy()
    cond_sale_arr = cond_sale.to_numpy()

    for i in range(len(idx)):
        if pos == 1:
            barras_en_pos += 1
            if cond_sale_arr[i] or barras_en_pos >= hold_max:
                salidas_largo_arr[i] = True
                pos = 0
                barras_en_pos = 0
                entradas_largo_arr[i] = False
                entradas_corto_arr[i] = False
                continue
            entradas_largo_arr[i] = False
            entradas_corto_arr[i] = False
        elif pos == -1:
            barras_en_pos += 1
            if cond_sale_arr[i] or barras_en_pos >= hold_max:
                salidas_corto_arr[i] = True
                pos = 0
                barras_en_pos = 0
                entradas_largo_arr[i] = False
                entradas_corto_arr[i] = False
                continue
            entradas_largo_arr[i] = False
            entradas_corto_arr[i] = False
        else:
            if entradas_largo_arr[i] and entradas_corto_arr[i]:
                entradas_corto_arr[i] = False
            if entradas_largo_arr[i]:
                pos = 1
                barras_en_pos = 0
            elif entradas_corto_arr[i]:
                pos = -1
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=idx)
    entradas_corto = pd.Series(entradas_corto_arr, index=idx)
    salidas_largo = pd.Series(salidas_largo_arr, index=idx)
    salidas_corto = pd.Series(salidas_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto