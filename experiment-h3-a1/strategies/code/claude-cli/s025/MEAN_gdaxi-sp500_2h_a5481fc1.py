import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (5, 30, "int"),
    "q_bajo": (0.05, 0.35, "float"),
    "d_filtro": (0.10, 0.40, "float"),
    "q_salida_global": (0.10, 0.40, "float"),
}


def _percentil_rango(close, high, low, ventana):
    max_n = high.rolling(ventana, min_periods=ventana).max()
    min_n = low.rolling(ventana, min_periods=ventana).min()
    rango = max_n - min_n
    pct = (close - min_n) / rango
    pct = pct.where(rango > 0, np.nan)
    return pct.clip(0.0, 1.0)


def indicators(df_a, df_b, ventana, q_bajo, d_filtro, q_salida_global):
    pct_a = _percentil_rango(df_a["close"], df_a["high"], df_a["low"], ventana)
    pct_b_raw = _percentil_rango(df_b["close"], df_b["high"], df_b["low"], ventana)
    pct_b = pct_b_raw.reindex(pct_a.index).ffill()

    out = pd.DataFrame(index=df_a.index)
    out["pct_gdaxi"] = pct_a
    out["pct_sp500"] = pct_b
    out["umbral_entrada_gdaxi"] = q_bajo
    out["umbral_entrada_sp500"] = q_bajo + d_filtro
    out["umbral_salida_sp500"] = q_salida_global
    out["divergencia"] = pct_b - pct_a
    return out


def generate_signals(df_a, df_b, ventana, q_bajo, d_filtro, q_salida_global):
    ind = indicators(df_a, df_b, ventana, q_bajo, d_filtro, q_salida_global)
    pct_a = ind["pct_gdaxi"]
    pct_b = ind["pct_sp500"]

    valido = pct_a.notna() & pct_b.notna()

    entradas_largo = valido & (pct_a < q_bajo) & (pct_b > (q_bajo + d_filtro))
    salidas_largo = valido & ((pct_a > 0.5) | (pct_b < q_salida_global))

    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    entradas_largo = entradas_largo.fillna(False)
    salidas_largo = salidas_largo.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto