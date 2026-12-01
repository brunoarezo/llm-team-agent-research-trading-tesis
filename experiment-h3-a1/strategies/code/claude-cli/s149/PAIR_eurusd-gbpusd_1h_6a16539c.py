import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (10, 100, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.5, "float"),
    "disp_mult": (1.1, 2.5, "float"),
    "hold_max": (10, 100, "int"),
}


def indicators(df_a, df_b, ventana, entry_z, exit_z, disp_mult, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    # Residuo (log-cociente) entre las dos patas líquidas.
    spread = np.log(close_a) - np.log(close_b)

    media = spread.rolling(ventana, min_periods=ventana).mean()
    desv = spread.rolling(ventana, min_periods=ventana).std(ddof=0)

    z = (spread - media) / desv

    # Filtro de dispersión estable: mediana causal de la desviación
    # sobre las últimas 4*ventana barras (solo pasado, sin lookahead).
    ventana_disp = max(4 * ventana, ventana)
    med_desv = desv.rolling(ventana_disp, min_periods=ventana).median()
    disp_ok = desv <= (disp_mult * med_desv)

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desv": desv,
            "z": z,
            "med_desv": med_desv,
            "disp_ok": disp_ok.astype(bool),
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, disp_mult, hold_max):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, disp_mult, hold_max)

    index = df_a.index
    n = len(index)

    # Copias explícitas y escribibles: evita el error "assignment
    # destination is read-only" al operar sobre arrays derivados de pandas.
    z_vals = np.asarray(ind["z"].to_numpy(copy=True), dtype=float)
    disp_vals = np.asarray(ind["disp_ok"].to_numpy(copy=True), dtype=bool)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        di = disp_vals[i]
        exited_this_bar = False

        if np.isnan(zi):
            if position != 0:
                bars_in_pos += 1
            continue

        if position == 1:
            bars_in_pos += 1
            if abs(zi) < exit_z or bars_in_pos >= hold_max:
                salidas_largo[i] = True
                position = 0
                bars_in_pos = 0
                exited_this_bar = True
        elif position == -1:
            bars_in_pos += 1
            if abs(zi) < exit_z or bars_in_pos >= hold_max:
                salidas_corto[i] = True
                position = 0
                bars_in_pos = 0
                exited_this_bar = True

        if position == 0 and not exited_this_bar and di:
            if zi < -entry_z:
                entradas_largo[i] = True
                position = 1
                bars_in_pos = 0
            elif zi > entry_z:
                entradas_corto[i] = True
                position = -1
                bars_in_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=index, dtype=bool)
    salidas_largo = pd.Series(salidas_largo, index=index, dtype=bool)
    entradas_corto = pd.Series(entradas_corto, index=index, dtype=bool)
    salidas_corto = pd.Series(salidas_corto, index=index, dtype=bool)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto