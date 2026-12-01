import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (10, 80, "int"),
    "atr_n": (5, 40, "int"),
    "umbral": (0.5, 3.0, "float"),
    "hold_max": (5, 100, "int"),
}


def _true_range_pct(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr / prev_close


def indicators(df_a, df_b, lookback, atr_n, umbral, hold_max):
    log_close_a = np.log(df_a["close"])
    log_close_b = np.log(df_b["close"])

    ret_acum_a = log_close_a - log_close_a.shift(lookback)
    ret_acum_b = log_close_b - log_close_b.shift(lookback)

    tr_pct_a = _true_range_pct(df_a)
    tr_pct_b = _true_range_pct(df_b)

    atr_pct_a = tr_pct_a.rolling(atr_n, min_periods=atr_n).mean()
    atr_pct_b = tr_pct_b.rolling(atr_n, min_periods=atr_n).mean()

    escala = (atr_pct_a + atr_pct_b).replace(0.0, np.nan)

    diff_ret = ret_acum_a - ret_acum_b
    ratio = diff_ret / escala

    out = pd.DataFrame(index=df_a.index)
    out["ret_acum_a"] = ret_acum_a
    out["ret_acum_b"] = ret_acum_b
    out["atr_pct_a"] = atr_pct_a
    out["atr_pct_b"] = atr_pct_b
    out["escala"] = escala
    out["diff_ret"] = diff_ret
    out["ratio"] = ratio
    return out


def generate_signals(df_a, df_b, lookback, atr_n, umbral, hold_max):
    ind = indicators(df_a, df_b, lookback, atr_n, umbral, hold_max)
    ratio = ind["ratio"]
    n = len(ratio)

    entradas_largo = pd.Series(False, index=ratio.index)
    salidas_largo = pd.Series(False, index=ratio.index)
    entradas_corto = pd.Series(False, index=ratio.index)
    salidas_corto = pd.Series(False, index=ratio.index)

    ratio_vals = ratio.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        r = ratio_vals[i]
        r_valida = not math.isnan(r)

        if posicion == 0:
            if r_valida:
                if r < -umbral:
                    entradas_largo.iloc[i] = True
                    posicion = 1
                    barras_en_pos = 0
                elif r > umbral:
                    entradas_corto.iloc[i] = True
                    posicion = -1
                    barras_en_pos = 0
        else:
            barras_en_pos += 1
            cruce_cero = r_valida and (
                (posicion == 1 and r >= 0.0) or (posicion == -1 and r <= 0.0)
            )
            vencido = barras_en_pos >= hold_max

            if cruce_cero or vencido:
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto