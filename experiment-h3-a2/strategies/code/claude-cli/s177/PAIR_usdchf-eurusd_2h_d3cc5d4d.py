import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "hold_max": (5, 100, "int"),
    "vol_pctl_min": (0.05, 0.4, "float"),
}


def indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max, vol_pctl_min):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    r = log_a + log_b

    media = r.rolling(window=ventana, min_periods=ventana).mean()
    desv = r.rolling(window=ventana, min_periods=ventana).std()

    z = (r - media) / desv

    desv_rank = desv.rolling(window=ventana, min_periods=ventana).rank(pct=True)

    out = pd.DataFrame(index=r.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["r"] = r
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["desv_rank"] = desv_rank
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, hold_max, vol_pctl_min):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max, vol_pctl_min)

    z = ind["z"]
    desv_rank = ind["desv_rank"]

    valid = z.notna() & desv_rank.notna()
    vol_ok = desv_rank >= vol_pctl_min

    idx = z.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.values
    valid_vals = valid.values
    vol_ok_vals = vol_ok.values

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        if not valid_vals[i]:
            if posicion != 0:
                barras_en_posicion += 1
            continue

        zi = z_vals[i]

        if posicion == 0:
            if vol_ok_vals[i]:
                if zi < -entry_z:
                    entradas_largo.iloc[i] = True
                    posicion = 1
                    barras_en_posicion = 0
                elif zi > entry_z:
                    entradas_corto.iloc[i] = True
                    posicion = -1
                    barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if abs(zi) < exit_z or barras_en_posicion >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if abs(zi) < exit_z or barras_en_posicion >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto