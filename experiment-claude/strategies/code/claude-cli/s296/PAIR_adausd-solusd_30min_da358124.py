import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.5, "float"),
    "mult_atr": (1.0, 4.0, "float"),
    "hold_max": (10, 200, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    a = df["high"] - df["low"]
    b = (df["high"] - prev_close).abs()
    c = (df["low"] - prev_close).abs()
    return pd.concat([a, b, c], axis=1).max(axis=1)


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, mult_atr, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    ret_a = log_a.diff()
    ret_b = log_b.diff()

    spread_ret = ret_a - ret_b
    spread_acum = spread_ret.cumsum()

    media = spread_acum.rolling(ventana, min_periods=ventana).mean()
    desv = spread_acum.rolling(ventana, min_periods=ventana).std()

    z = (spread_acum - media) / desv.replace(0.0, np.nan)

    tr_a = _true_range(df_a)
    tr_b = _true_range(df_b)
    atr_a = tr_a.rolling(ventana, min_periods=ventana).mean()
    atr_b = tr_b.rolling(ventana, min_periods=ventana).mean()

    # rango verdadero de la barra previa ya cerrada (evita usar la barra actual)
    tr_a_prev = tr_a.shift(1)
    tr_b_prev = tr_b.shift(1)
    atr_a_prev = atr_a.shift(1)
    atr_b_prev = atr_b.shift(1)

    excess_a = tr_a_prev / atr_a_prev.replace(0.0, np.nan)
    excess_b = tr_b_prev / atr_b_prev.replace(0.0, np.nan)

    # liquidacion forzada en la pata rezagada: cuando el spread esta barato (z<0)
    # la pata rezagada es A (subio menos / cayo mas), cuando esta caro la rezagada es B
    liq_evidence_barato = excess_a >= mult_atr
    liq_evidence_caro = excess_b >= mult_atr

    out = pd.DataFrame(index=df_a.index)
    out["spread_ret"] = spread_ret
    out["spread_acum"] = spread_acum
    out["media_spread"] = media
    out["desv_spread"] = desv
    out["z"] = z
    out["atr_a_prev"] = atr_a_prev
    out["atr_b_prev"] = atr_b_prev
    out["excess_a"] = excess_a
    out["excess_b"] = excess_b
    out["liq_evidence_barato"] = liq_evidence_barato
    out["liq_evidence_caro"] = liq_evidence_caro
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, mult_atr, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, mult_atr, hold_max)

    z = ind["z"]
    liq_barato = ind["liq_evidence_barato"].fillna(False)
    liq_caro = ind["liq_evidence_caro"].fillna(False)

    valid = z.notna()

    cond_largo = valid & (z < -umbral_entrada) & liq_barato
    cond_corto = valid & (z > umbral_entrada) & liq_caro
    cond_salida_z = valid & (z.abs() < umbral_salida)

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    posicion = 0  # 0 flat, 1 largo, -1 corto
    barras_en_pos = 0

    cond_largo_arr = cond_largo.to_numpy()
    cond_corto_arr = cond_corto.to_numpy()
    cond_salida_arr = cond_salida_z.to_numpy()

    ent_l = np.zeros(n, dtype=bool)
    sal_l = np.zeros(n, dtype=bool)
    ent_c = np.zeros(n, dtype=bool)
    sal_c = np.zeros(n, dtype=bool)

    for i in range(n):
        if posicion == 0:
            if cond_largo_arr[i]:
                posicion = 1
                barras_en_pos = 1
                ent_l[i] = True
            elif cond_corto_arr[i]:
                posicion = -1
                barras_en_pos = 1
                ent_c[i] = True
        elif posicion == 1:
            barras_en_pos += 1
            if cond_salida_arr[i] or barras_en_pos > hold_max:
                sal_l[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if cond_salida_arr[i] or barras_en_pos > hold_max:
                sal_c[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(ent_l, index=z.index)
    salidas_largo = pd.Series(sal_l, index=z.index)
    entradas_corto = pd.Series(ent_c, index=z.index)
    salidas_corto = pd.Series(sal_c, index=z.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto