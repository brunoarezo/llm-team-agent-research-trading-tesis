import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana_ret": (6, 24, "int"),
    "ventana_z": (30, 150, "int"),
    "entry_z": (1.2, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "hold_max": (10, 60, "int"),
}


def indicators(df_a, df_b, ventana_ret, ventana_z, entry_z, exit_z, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    # Retorno logaritmico acumulado sobre las ultimas 'ventana_ret' barras cerradas.
    r_a = log_a.diff(ventana_ret)
    r_b = log_b.diff(ventana_ret)

    # Divergencia de retorno (no de nivel): d = r_b - r_a
    d = r_b - r_a

    media_d = d.rolling(window=ventana_z, min_periods=ventana_z).mean()
    std_d = d.rolling(window=ventana_z, min_periods=ventana_z).std()

    z_d = (d - media_d) / std_d.replace(0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["r_a"] = r_a
    out["r_b"] = r_b
    out["d"] = d
    out["media_d"] = media_d
    out["std_d"] = std_d
    out["z_d"] = z_d
    out["entry_z"] = entry_z
    out["exit_z"] = exit_z
    out["hold_max"] = hold_max

    return out


def generate_signals(df_a, df_b, ventana_ret, ventana_z, entry_z, exit_z, hold_max):
    ind = indicators(df_a, df_b, ventana_ret, ventana_z, entry_z, exit_z, hold_max)
    z = ind["z_d"]

    n = len(z)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    for i in range(n):
        zv = z_vals[i]
        valido = not math.isnan(zv) if zv is not None else False
        valido = valido and not (isinstance(zv, float) and np.isnan(zv))

        if en_largo:
            barras_en_pos += 1
            if valido and zv > -exit_z:
                salidas_largo.iloc[i] = True
                en_largo = False
                barras_en_pos = 0
            elif barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                en_largo = False
                barras_en_pos = 0
            continue

        if en_corto:
            barras_en_pos += 1
            if valido and zv < exit_z:
                salidas_corto.iloc[i] = True
                en_corto = False
                barras_en_pos = 0
            elif barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                en_corto = False
                barras_en_pos = 0
            continue

        if not valido:
            continue

        if zv < -entry_z:
            entradas_largo.iloc[i] = True
            en_largo = True
            barras_en_pos = 0
        elif zv > entry_z:
            entradas_corto.iloc[i] = True
            en_corto = True
            barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto