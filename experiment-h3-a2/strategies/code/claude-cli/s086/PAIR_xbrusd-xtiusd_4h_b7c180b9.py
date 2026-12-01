import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_largo": (250, 1500, "int"),
    "p_bajo": (2.0, 30.0, "float"),
    "p_alto": (70.0, 98.0, "float"),
    "hold_max": (20, 400, "int"),
}


def _pct_rank_ultimo(ventana):
    # Percentil (0-100) del último valor de la ventana dentro de la propia ventana.
    ultimo = ventana[-1]
    return (ventana <= ultimo).sum() / len(ventana) * 100.0


def indicators(df_a, df_b, n_largo, p_bajo, p_alto, hold_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a["close"].loc[idx]
    close_b = df_b["close"].loc[idx]

    # Diferencial estructural en log (Brent - WTI)
    d = np.log(close_a) - np.log(close_b)

    # Percentil del diferencial dentro de la ventana larga (usa solo barras cerradas)
    pct_d = d.rolling(window=n_largo, min_periods=n_largo).apply(
        _pct_rank_ultimo, raw=True
    )

    out = pd.DataFrame(index=idx)
    out["d"] = d
    out["pct_d"] = pct_d
    out["umbral_bajo"] = float(p_bajo)
    out["umbral_alto"] = float(p_alto)

    return out


def generate_signals(df_a, df_b, n_largo, p_bajo, p_alto, hold_max):
    ind = indicators(df_a, df_b, n_largo, p_bajo, p_alto, hold_max)
    pct_d = ind["pct_d"]
    idx = ind.index
    n = len(idx)

    entradas_largo = [False] * n
    salidas_largo = [False] * n
    entradas_corto = [False] * n
    salidas_corto = [False] * n

    pos = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    barras_en_pos = 0
    p_prev = np.nan

    for i in range(n):
        p = pct_d.iat[i]

        cond_barato = (not np.isnan(p)) and (p < p_bajo)
        cond_caro = (not np.isnan(p)) and (p > p_alto)
        cond_barato_prev = (not np.isnan(p_prev)) and (p_prev < p_bajo)
        cond_caro_prev = (not np.isnan(p_prev)) and (p_prev > p_alto)
        cond_central = (not np.isnan(p)) and (40.0 <= p <= 60.0)

        if pos != 0:
            barras_en_pos += 1
            if cond_central or barras_en_pos >= hold_max:
                if pos == 1:
                    salidas_largo[i] = True
                else:
                    salidas_corto[i] = True
                pos = 0
                barras_en_pos = 0
        else:
            # Entrada solo en el cruce hacia la zona extrema, y solo si está plano
            if cond_barato and not cond_barato_prev:
                entradas_largo[i] = True
                pos = 1
                barras_en_pos = 0
            elif cond_caro and not cond_caro_prev:
                entradas_corto[i] = True
                pos = -1
                barras_en_pos = 0

        p_prev = p

    entradas_largo = pd.Series(entradas_largo, index=idx, dtype=bool)
    salidas_largo = pd.Series(salidas_largo, index=idx, dtype=bool)
    entradas_corto = pd.Series(entradas_corto, index=idx, dtype=bool)
    salidas_corto = pd.Series(salidas_corto, index=idx, dtype=bool)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto