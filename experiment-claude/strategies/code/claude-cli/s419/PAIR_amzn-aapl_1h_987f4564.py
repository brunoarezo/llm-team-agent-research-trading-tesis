import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_ret": (2, 20, "int"),
    "atr_len": (5, 60, "int"),
    "umbral": (0.5, 4.0, "float"),
    "hold_max": (3, 30, "int"),
}


def _atr_relativo(df, atr_len):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()
    return atr / close


def _ratio_spread(df_a, df_b, n_ret, atr_len):
    log_close_a = np.log(df_a["close"])
    log_close_b = np.log(df_b["close"])

    ret_a = log_close_a - log_close_a.shift(n_ret)
    ret_b = log_close_b - log_close_b.shift(n_ret)

    diff = ret_a - ret_b

    atr_rel_a = _atr_relativo(df_a, atr_len)
    atr_rel_b = _atr_relativo(df_b, atr_len)

    denom = atr_rel_a + atr_rel_b
    denom = denom.replace(0.0, np.nan)

    ratio = diff / denom
    return ratio, diff, denom


def indicators(df_a, df_b, n_ret, atr_len, umbral, hold_max):
    ratio, diff, denom = _ratio_spread(df_a, df_b, n_ret, atr_len)

    out = pd.DataFrame(index=df_a.index)
    out["ret_diff"] = diff
    out["denom_atr"] = denom
    out["ratio"] = ratio
    out["umbral_sup"] = umbral
    out["umbral_inf"] = -umbral
    return out


def generate_signals(df_a, df_b, n_ret, atr_len, umbral, hold_max):
    ratio, _, _ = _ratio_spread(df_a, df_b, n_ret, atr_len)

    n = len(ratio)
    idx = ratio.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    ratio_vals = ratio.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        r = ratio_vals[i]
        r_valido = not np.isnan(r)

        if posicion != 0:
            barras_en_pos += 1

        if posicion == 1:
            cruzo_cero = r_valido and r >= 0.0
            tiempo_agotado = barras_en_pos >= hold_max
            if cruzo_cero or tiempo_agotado:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            cruzo_cero = r_valido and r <= 0.0
            tiempo_agotado = barras_en_pos >= hold_max
            if cruzo_cero or tiempo_agotado:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

        if posicion == 0 and r_valido:
            if r < -umbral:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif r > umbral:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto