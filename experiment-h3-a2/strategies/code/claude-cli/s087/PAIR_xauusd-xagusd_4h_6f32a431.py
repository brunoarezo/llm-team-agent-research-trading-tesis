import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_n": (5, 60, "int"),        # ventana para la vol realizada de cada pata
    "anchor_n": (20, 200, "int"),   # ventana de referencia (media/desv) del ratio de vols
    "z_entry": (1.0, 3.0, "float"), # umbral de entrada en desviaciones
    "z_exit": (0.1, 1.5, "float"),  # umbral de salida (normalización) en desviaciones
    "hold_max": (5, 120, "int"),    # barras máximas en posición antes de forzar salida
}


def indicators(df_a, df_b, vol_n, anchor_n, z_entry, z_exit, hold_max):
    # df_a = xauusd (oro), df_b = xagusd (plata)
    ret_a = np.log(df_a["close"]).diff()
    ret_b = np.log(df_b["close"]).diff()

    vol_a = ret_a.rolling(vol_n).std()
    vol_b = ret_b.rolling(vol_n).std()

    # r = vol relativa de la plata frente al oro
    r = vol_b / vol_a

    mean_r = r.rolling(anchor_n).mean()
    std_r = r.rolling(anchor_n).std()

    z = (r - mean_r) / std_r

    out = pd.DataFrame(
        {
            "vol_a": vol_a,
            "vol_b": vol_b,
            "r": r,
            "mean_r": mean_r,
            "std_r": std_r,
            "z": z,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, vol_n, anchor_n, z_entry, z_exit, hold_max):
    ind = indicators(df_a, df_b, vol_n, anchor_n, z_entry, z_exit, hold_max)
    z = ind["z"]
    idx = z.index
    n = len(idx)

    long_entry = pd.Series(False, index=idx)
    long_exit = pd.Series(False, index=idx)
    short_entry = pd.Series(False, index=idx)
    short_exit = pd.Series(False, index=idx)

    z_vals = z.values

    position = 0  # 0 = plano, 1 = largo el spread (compra A/oro, vende B/plata), -1 = corto el spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            continue

        if position == 0:
            # r muy por encima de su media -> vol de la plata excesiva frente al oro
            # -> se espera normalización: largo el spread (compra oro, vende plata)
            if zi > z_entry:
                long_entry.iloc[i] = True
                position = 1
                bars_in_pos = 0
            # r muy por debajo de su media -> vol de la plata deprimida frente al oro
            # -> corto el spread (vende oro, compra plata)
            elif zi < -z_entry:
                short_entry.iloc[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            normalized = abs(zi) <= z_exit
            timed_out = bars_in_pos >= hold_max

            if position == 1 and (normalized or timed_out):
                long_exit.iloc[i] = True
                position = 0
                bars_in_pos = 0
            elif position == -1 and (normalized or timed_out):
                short_exit.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return long_entry, long_exit, short_entry, short_exit