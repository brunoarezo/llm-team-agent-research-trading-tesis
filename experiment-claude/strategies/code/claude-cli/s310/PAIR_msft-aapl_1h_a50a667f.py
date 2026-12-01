import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ma_n": (20, 200, "int"),
    "k_in": (1.0, 3.0, "float"),
    "k_out": (0.1, 1.5, "float"),
    "p_max": (0.5, 0.95, "float"),
    "hold_max": (5, 60, "int"),
}


def _compute_spread(df_a, df_b, ma_n):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    s = (log_a - log_b).astype(float)
    s = s.reindex(df_a.index)

    media = s.rolling(window=ma_n, min_periods=ma_n).mean()
    desv = s.rolling(window=ma_n, min_periods=ma_n).std()

    vol_win = max(ma_n * 5, 100)
    desv_pct = desv.rolling(window=vol_win, min_periods=vol_win).rank(pct=True)

    return s, media, desv, desv_pct


def indicators(df_a, df_b, ma_n, k_in, k_out, p_max, hold_max):
    s, media, desv, desv_pct = _compute_spread(df_a, df_b, ma_n)

    z = (s - media) / desv.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = s
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["desv_pct"] = desv_pct
    out["banda_sup_in"] = media + k_in * desv
    out["banda_inf_in"] = media - k_in * desv
    out["banda_sup_out"] = media + k_out * desv
    out["banda_inf_out"] = media - k_out * desv

    return out


def generate_signals(df_a, df_b, ma_n, k_in, k_out, p_max, hold_max):
    ind = indicators(df_a, df_b, ma_n, k_in, k_out, p_max, hold_max)

    idx = df_a.index
    z = ind["z"]
    desv_pct = ind["desv_pct"]

    valido = z.notna() & desv_pct.notna()
    regimen_ok = valido & (desv_pct < p_max)

    raw_entradas_largo = (regimen_ok & (z < -k_in)).to_numpy(copy=True)
    raw_entradas_corto = (regimen_ok & (z > k_in)).to_numpy(copy=True)
    salida_umbral = (valido & (z.abs() < k_out)).to_numpy(copy=True)

    n = len(idx)
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plana, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        if posicion == 1:
            barras_en_pos += 1
            if salida_umbral[i] or barras_en_pos >= hold_max:
                salidas_largo[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if salida_umbral[i] or barras_en_pos >= hold_max:
                salidas_corto[i] = True
                posicion = 0
                barras_en_pos = 0

        if posicion == 0:
            if raw_entradas_largo[i] and not raw_entradas_corto[i]:
                entradas_largo[i] = True
                posicion = 1
                barras_en_pos = 0
            elif raw_entradas_corto[i] and not raw_entradas_largo[i]:
                entradas_corto[i] = True
                posicion = -1
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto