import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "act_min": (1.0, 2.5, "float"),
    "hold_max": (10, 150, "int"),
}


def indicators(df_a, df_b, ventana, z_entry, z_exit, act_min, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]
    vol_a = df_a["volume"]
    vol_b = df_b["volume"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    s = log_a - log_b

    media_s = s.rolling(ventana, min_periods=ventana).mean()
    std_s = s.rolling(ventana, min_periods=ventana).std(ddof=0)
    z = (s - media_s) / std_s

    media_vol_a = vol_a.rolling(ventana, min_periods=ventana).mean()
    media_vol_b = vol_b.rolling(ventana, min_periods=ventana).mean()

    rel_a = vol_a / media_vol_a
    rel_b = vol_b / media_vol_b
    r = rel_b / rel_a

    out = pd.DataFrame(index=df_a.index)
    out["s"] = s
    out["media_s"] = media_s
    out["std_s"] = std_s
    out["z"] = z
    out["rel_vol_a"] = rel_a
    out["rel_vol_b"] = rel_b
    out["r"] = r
    return out


def generate_signals(df_a, df_b, ventana, z_entry, z_exit, act_min, hold_max):
    ind = indicators(df_a, df_b, ventana, z_entry, z_exit, act_min, hold_max)
    z = ind["z"]
    r = ind["r"]

    valid = z.notna() & r.notna()

    cond_barato = valid & (z < -z_entry) & (r > act_min)
    cond_caro = valid & (z > z_entry) & (r > act_min)
    cond_cierre_z = valid & (z.abs() < z_exit)

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    cond_barato_arr = cond_barato.to_numpy()
    cond_caro_arr = cond_caro.to_numpy()
    cond_cierre_arr = cond_cierre_z.to_numpy()

    el = np.zeros(n, dtype=bool)
    sl = np.zeros(n, dtype=bool)
    ec = np.zeros(n, dtype=bool)
    sc = np.zeros(n, dtype=bool)

    for i in range(n):
        if posicion == 1:
            barras_en_pos += 1
            if cond_cierre_arr[i] or barras_en_pos >= hold_max:
                sl[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if cond_cierre_arr[i] or barras_en_pos >= hold_max:
                sc[i] = True
                posicion = 0
                barras_en_pos = 0

        if posicion == 0:
            if cond_barato_arr[i]:
                el[i] = True
                posicion = 1
                barras_en_pos = 0
            elif cond_caro_arr[i]:
                ec[i] = True
                posicion = -1
                barras_en_pos = 0

    entradas_largo = pd.Series(el, index=df_a.index)
    salidas_largo = pd.Series(sl, index=df_a.index)
    entradas_corto = pd.Series(ec, index=df_a.index)
    salidas_corto = pd.Series(sc, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto