import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entrada_z": (1.5, 3.5, "float"),
    "salida_z": (0.0, 1.0, "float"),
    "vol_min": (0.4, 0.8, "float"),
    "hold_max": (10, 60, "int"),
}


def indicators(df_a, df_b, ventana, entrada_z, salida_z, vol_min, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)
    media = log_ratio.rolling(ventana).mean()
    desv = log_ratio.rolling(ventana).std()
    z = (log_ratio - media) / desv

    ret_a = close_a.pct_change()
    ret_b = close_b.pct_change()
    vol_a = ret_a.rolling(ventana).std()
    vol_b = ret_b.rolling(ventana).std()
    vol_ratio = vol_a / vol_b

    banda_ok = (vol_ratio > vol_min) & (vol_ratio < (1.0 / vol_min))

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["vol_a"] = vol_a
    out["vol_b"] = vol_b
    out["vol_ratio"] = vol_ratio
    out["banda_ok"] = banda_ok
    return out


def generate_signals(df_a, df_b, ventana, entrada_z, salida_z, vol_min, hold_max):
    ind = indicators(df_a, df_b, ventana, entrada_z, salida_z, vol_min, hold_max)
    z = ind["z"]
    banda_ok = ind["banda_ok"]

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    banda_vals = banda_ok.to_numpy()

    estado = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    ent_l = np.zeros(n, dtype=bool)
    sal_l = np.zeros(n, dtype=bool)
    ent_c = np.zeros(n, dtype=bool)
    sal_c = np.zeros(n, dtype=bool)

    for i in range(n):
        zv = z_vals[i]
        bok = banda_vals[i]

        if np.isnan(zv) or not np.isfinite(zv):
            if estado != 0:
                barras_en_pos += 1
            continue

        if estado == 0:
            if bok and zv < -entrada_z:
                ent_l[i] = True
                estado = 1
                barras_en_pos = 0
            elif bok and zv > entrada_z:
                ent_c[i] = True
                estado = -1
                barras_en_pos = 0
        elif estado == 1:
            barras_en_pos += 1
            salir = (zv > -salida_z) or (not bok) or (barras_en_pos >= hold_max)
            if salir:
                sal_l[i] = True
                estado = 0
                barras_en_pos = 0
        elif estado == -1:
            barras_en_pos += 1
            salir = (zv < salida_z) or (not bok) or (barras_en_pos >= hold_max)
            if salir:
                sal_c[i] = True
                estado = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(ent_l, index=idx)
    salidas_largo = pd.Series(sal_l, index=idx)
    entradas_corto = pd.Series(ent_c, index=idx)
    salidas_corto = pd.Series(sal_c, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto