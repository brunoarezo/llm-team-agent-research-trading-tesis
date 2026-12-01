import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k": (5, 40, "int"),               # ventana (barras) para el retorno acumulado de cada pata
    "d_umbral": (0.003, 0.03, "float"),  # umbral de dislocación relativa ndx - sp500 (fracción)
    "n": (20, 120, "int"),             # ventana (barras) para el percentil del rango normalizado
    "percentil": (0.65, 0.95, "float"),  # percentil mínimo de expansión de rango en ndx
    "hold_max": (5, 50, "int"),        # barras máximas que se mantiene la posición
}


def _rolling_percentile_rank(series, n):
    """
    Percentil (0-1) del último valor de la ventana trailing de tamaño n,
    calculado únicamente con datos hasta la barra actual (sin lookahead).
    """
    def _pct(arr):
        last = arr[-1]
        return (arr <= last).mean()

    return series.rolling(window=n, min_periods=n).apply(_pct, raw=True)


def indicators(df_a, df_b, k, d_umbral, n, percentil, hold_max):
    # Convención: df_a = ndx, df_b = sp500 (orden dado en el contrato).
    close_a = df_a["close"]
    close_b = df_b["close"]

    # Retorno acumulado de cada pata sobre las últimas k barras (sin usar futuro:
    # shift(k) mira k barras hacia atrás, nunca hacia adelante).
    ret_a_k = close_a / close_a.shift(k) - 1.0
    ret_b_k = close_b / close_b.shift(k) - 1.0

    # Dislocación relativa: cuánto más/menos se movió ndx frente a sp500 en la ventana k.
    d = ret_a_k - ret_b_k

    # Rango normalizado por barra de cada pata (expansión de volatilidad intrabarra).
    r_ndx = (df_a["high"] - df_a["low"]) / df_a["close"]
    r_sp500 = (df_b["high"] - df_b["low"]) / df_b["close"]

    # Percentil rolling (trailing) del rango de ndx dentro de sus últimas n barras.
    r_ndx_pct = _rolling_percentile_rank(r_ndx, n)

    out = pd.DataFrame(
        {
            "ret_a_k": ret_a_k,
            "ret_b_k": ret_b_k,
            "d": d,
            "r_ndx": r_ndx,
            "r_sp500": r_sp500,
            "r_ndx_pct": r_ndx_pct,
            "d_umbral": d_umbral,
            "percentil": percentil,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, k, d_umbral, n, percentil, hold_max):
    ind = indicators(df_a, df_b, k, d_umbral, n, percentil, hold_max)
    d = ind["d"]
    r_pct = ind["r_ndx_pct"]

    idx = df_a.index
    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    position = 0  # 0 = plano, 1 = largo el spread (compra ndx / vende sp500), -1 = corto el spread
    bars_in_pos = 0

    d_vals = d.to_numpy()
    r_vals = r_pct.to_numpy()

    for i in range(len(idx)):
        di = d_vals[i]
        rp = r_vals[i]

        if np.isnan(di) or np.isnan(rp):
            continue

        if position == 0:
            # Spread barato: ndx cayó relativamente mucho frente a sp500,
            # y esa caída vino acompañada de expansión de rango en ndx (flujo concentrado).
            if di < -d_umbral and rp >= percentil:
                entradas_largo.iat[i] = True
                position = 1
                bars_in_pos = 0
            # Spread caro: ndx subió relativamente mucho frente a sp500,
            # con expansión de rango en ndx.
            elif di > d_umbral and rp >= percentil:
                entradas_corto.iat[i] = True
                position = -1
                bars_in_pos = 0

        elif position == 1:
            bars_in_pos += 1
            if di >= 0.0 or bars_in_pos >= hold_max:
                salidas_largo.iat[i] = True
                position = 0
                bars_in_pos = 0

        elif position == -1:
            bars_in_pos += 1
            if di <= 0.0 or bars_in_pos >= hold_max:
                salidas_corto.iat[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto