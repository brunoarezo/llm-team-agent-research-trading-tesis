import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana_atr": (5, 30, "int"),
    "ventana_vol": (20, 120, "int"),
    "umbral_mov": (0.5, 3.0, "float"),
    "umbral_disloc": (1.0, 4.0, "float"),
    "umbral_salida": (0.1, 1.5, "float"),
}


def _atr(df, ventana_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(ventana_atr, min_periods=ventana_atr).mean()
    return atr


def indicators(df_a, df_b, ventana_atr, ventana_vol, umbral_mov, umbral_disloc, umbral_salida):
    idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[idx]
    b = df_b.loc[idx]

    r_a = a["close"].pct_change()
    r_b = b["close"].pct_change()

    atr_a = _atr(a, ventana_atr)
    atr_b = _atr(b, ventana_atr)

    mov_conjunto = r_a.abs().where(r_a.abs() < r_b.abs(), r_b.abs())
    mov_min = pd.concat([r_a.abs(), r_b.abs()], axis=1).min(axis=1)

    atr_ref_a = (atr_a / a["close"].shift(1))
    atr_ref_b = (atr_b / b["close"].shift(1))
    atr_ref_min = pd.concat([atr_ref_a, atr_ref_b], axis=1).min(axis=1)

    diff = r_b - r_a
    std_diff = diff.rolling(ventana_vol, min_periods=ventana_vol).std()

    mismo_signo = (np.sign(r_a) == np.sign(r_b)) & (r_a != 0) & (r_b != 0)

    df = pd.DataFrame(index=idx)
    df["r_a"] = r_a
    df["r_b"] = r_b
    df["diff"] = diff
    df["std_diff"] = std_diff
    df["mov_min"] = mov_min
    df["atr_ref_min"] = atr_ref_min
    df["mismo_signo"] = mismo_signo
    df["movimiento_grande"] = mov_min > (umbral_mov * atr_ref_min)
    df["disloc_score"] = diff / std_diff.replace(0, np.nan)

    return df


def generate_signals(df_a, df_b, ventana_atr, ventana_vol, umbral_mov, umbral_disloc, umbral_salida):
    ind = indicators(df_a, df_b, ventana_atr, ventana_vol, umbral_mov, umbral_disloc, umbral_salida)

    diff = ind["diff"]
    std_diff = ind["std_diff"]
    mismo_signo = ind["mismo_signo"]
    movimiento_grande = ind["movimiento_grande"]

    valido = mismo_signo & movimiento_grande & std_diff.notna() & (std_diff > 0)

    # Spread BARATO (largo): eur rezagado, r_gbp - r_eur = diff supera umbral -> comprar spread
    entradas_largo = valido & (diff > (umbral_disloc * std_diff))

    # Spread CARO (corto): r_eur - r_gbp supera umbral -> vender spread
    entradas_corto = valido & ((-diff) > (umbral_disloc * std_diff))

    # Asegurar exclusividad (por construcción ya lo son, pero se fuerza por seguridad)
    entradas_corto = entradas_corto & (~entradas_largo)

    n = len(diff)
    salidas_largo = pd.Series(False, index=diff.index)
    salidas_corto = pd.Series(False, index=diff.index)

    valores = diff.values
    stds = std_diff.values
    idx_vals = diff.index

    en_largo = False
    en_corto = False
    barras_desde_entrada = 0

    el_arr = entradas_largo.values
    ec_arr = entradas_corto.values

    sal_largo_arr = np.zeros(n, dtype=bool)
    sal_corto_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        d = valores[i]
        s = stds[i]
        normalizado = (not np.isnan(s)) and (s > 0) and (abs(d) <= umbral_salida * s)

        if en_largo:
            barras_desde_entrada += 1
            if normalizado or barras_desde_entrada >= _hold_max(ventana_vol):
                sal_largo_arr[i] = True
                en_largo = False
                barras_desde_entrada = 0
        elif en_corto:
            barras_desde_entrada += 1
            if normalizado or barras_desde_entrada >= _hold_max(ventana_vol):
                sal_corto_arr[i] = True
                en_corto = False
                barras_desde_entrada = 0

        if not en_largo and not en_corto:
            if el_arr[i]:
                en_largo = True
                barras_desde_entrada = 0
            elif ec_arr[i]:
                en_corto = True
                barras_desde_entrada = 0

    salidas_largo = pd.Series(sal_largo_arr, index=idx_vals)
    salidas_corto = pd.Series(sal_corto_arr, index=idx_vals)

    # Exclusividad final entre las cuatro series
    entradas_largo = entradas_largo & (~entradas_corto)
    salidas_largo = salidas_largo & (~salidas_corto)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto


def _hold_max(ventana_vol):
    # hold_max derivado de ventana_vol para no exceder 5 parámetros libres,
    # manteniendo una relación simple y estable con la ventana de volatilidad.
    return int(max(6, round(ventana_vol / 2)))