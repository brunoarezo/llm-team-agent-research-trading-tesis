import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.0, 1.5, "float"),
    "hold_max": (10, 300, "int"),
    "disp_ventana": (100, 1000, "int"),
}


def indicators(df_a, df_b, ventana, z_entry, z_exit, hold_max, disp_ventana):
    idx = df_a.index

    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a - log_b
    media = spread.rolling(ventana, min_periods=ventana).mean()
    sigma = spread.rolling(ventana, min_periods=ventana).std()
    z = (spread - media) / sigma

    disp_mediana = sigma.rolling(disp_ventana, min_periods=disp_ventana).median()
    filtro_disp = sigma > disp_mediana

    out = pd.DataFrame(
        {
            "log_a": log_a,
            "log_b": log_b,
            "spread": spread,
            "media": media,
            "sigma": sigma,
            "z": z,
            "disp_mediana": disp_mediana,
            "filtro_disp": filtro_disp,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana, z_entry, z_exit, hold_max, disp_ventana):
    ind = indicators(df_a, df_b, ventana, z_entry, z_exit, hold_max, disp_ventana)

    idx = df_a.index
    z = ind["z"]
    filtro = ind["filtro_disp"].fillna(False)

    barato = (z <= -z_entry) & filtro
    caro = (z >= z_entry) & filtro
    centro = z.abs() <= z_exit

    barato = barato.fillna(False).to_numpy()
    caro = caro.fillna(False).to_numpy()
    centro = centro.fillna(False).to_numpy()
    z_valid = z.notna().to_numpy()

    n = len(idx)
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        if not z_valid[i]:
            continue

        if position == 0:
            if barato[i]:
                position = 1
                bars_in_pos = 0
                entradas_largo[i] = True
            elif caro[i]:
                position = -1
                bars_in_pos = 0
                entradas_corto[i] = True
        elif position == 1:
            bars_in_pos += 1
            if centro[i] or bars_in_pos >= hold_max:
                salidas_largo[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if centro[i] or bars_in_pos >= hold_max:
                salidas_corto[i] = True
                position = 0
                bars_in_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto