import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 300, "int"),
    "entrada_z": (1.2, 3.5, "float"),
    "salida_z": (0.1, 1.2, "float"),
    "act_min": (1.0, 3.5, "float"),
    "hold_max": (10, 150, "int"),
}


def indicators(df_a, df_b, ventana, entrada_z, salida_z, act_min, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]
    vol_a = df_a["volume"]

    idx = close_a.index.intersection(close_b.index)
    close_a = close_a.reindex(idx)
    close_b = close_b.reindex(idx)
    vol_a = vol_a.reindex(idx)

    log_ratio = np.log(close_a) - np.log(close_b)

    media = log_ratio.rolling(window=ventana, min_periods=ventana).mean()
    desv = log_ratio.rolling(window=ventana, min_periods=ventana).std()
    z = (log_ratio - media) / desv.replace(0.0, np.nan)

    act_media = vol_a.rolling(window=ventana, min_periods=ventana).mean()
    act = vol_a / act_media.replace(0.0, np.nan)

    out = pd.DataFrame(index=idx)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["act"] = act

    return out


def generate_signals(df_a, df_b, ventana, entrada_z, salida_z, act_min, hold_max):
    ind = indicators(df_a, df_b, ventana, entrada_z, salida_z, act_min, hold_max)
    idx = ind.index

    z = ind["z"]
    act = ind["act"]

    valid = z.notna() & act.notna()

    entradas_largo = (z < -entrada_z) & (act > act_min) & valid
    entradas_corto = (z > entrada_z) & (act > act_min) & valid

    # Mutuamente excluyentes por construcción (z no puede ser < -x y > x a la vez)

    salidas_largo = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    position = 0  # 1 = largo spread, -1 = corto spread, 0 = plano
    bars_in_pos = 0

    entradas_largo_out = pd.Series(False, index=idx)
    entradas_corto_out = pd.Series(False, index=idx)

    z_vals = z.values
    act_vals = act.values
    valid_vals = valid.values

    for i in range(len(idx)):
        zi = z_vals[i]
        v = valid_vals[i]
        want_long = v and (zi < -entrada_z) and (act_vals[i] > act_min)
        want_short = v and (zi > entrada_z) and (act_vals[i] > act_min)

        if position == 1:
            bars_in_pos += 1
            exit_cond = (v and abs(zi) < salida_z) or (bars_in_pos >= hold_max)
            if exit_cond:
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            exit_cond = (v and abs(zi) < salida_z) or (bars_in_pos >= hold_max)
            if exit_cond:
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

        if position == 0:
            if want_long:
                entradas_largo_out.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif want_short:
                entradas_corto_out.iloc[i] = True
                position = -1
                bars_in_pos = 0

    return entradas_largo_out, salidas_largo, entradas_corto_out, salidas_corto