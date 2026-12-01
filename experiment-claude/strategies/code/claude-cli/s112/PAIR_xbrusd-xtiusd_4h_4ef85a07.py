import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback_largo": (150, 600, "int"),
    "lookback_corto": (10, 60, "int"),
    "k_entrada": (1.0, 3.0, "float"),
    "hold_max": (20, 150, "int"),
    "pct_min_vol": (10.0, 50.0, "float"),
}


def _spread_stats(df_a, df_b, lookback_largo, lookback_corto):
    s = np.log(df_a["close"]) - np.log(df_b["close"])
    m = s.rolling(lookback_largo, min_periods=lookback_largo).mean()
    v = s.rolling(lookback_corto, min_periods=lookback_corto).std()
    return s, m, v


def indicators(df_a, df_b, lookback_largo, lookback_corto, k_entrada, hold_max, pct_min_vol):
    s, m, v = _spread_stats(df_a, df_b, lookback_largo, lookback_corto)

    # percentil de la volatilidad reciente del residuo sobre las ultimas 200 barras,
    # calculado solo con datos pasados (rolling, sin mirar al futuro)
    v_pct = v.rolling(200, min_periods=200).apply(
        lambda w: (w < w[-1]).sum() / len(w) * 100.0, raw=True
    )

    upper = m + k_entrada * v
    lower = m - k_entrada * v
    exit_band = 0.2 * v

    out = pd.DataFrame(index=s.index)
    out["spread"] = s
    out["media"] = m
    out["vol_residuo"] = v
    out["vol_percentil"] = v_pct
    out["banda_superior"] = upper
    out["banda_inferior"] = lower
    out["banda_salida"] = exit_band
    out["z_score"] = (s - m) / v
    return out


def generate_signals(df_a, df_b, lookback_largo, lookback_corto, k_entrada, hold_max, pct_min_vol):
    ind = indicators(df_a, df_b, lookback_largo, lookback_corto, k_entrada, hold_max, pct_min_vol)

    s = ind["spread"]
    m = ind["media"]
    v = ind["vol_residuo"]
    v_pct = ind["vol_percentil"]

    valido = s.notna() & m.notna() & v.notna() & v_pct.notna() & (v > 0)
    vol_suficiente = v_pct > pct_min_vol

    # spread barato -> largo el spread (comprar A=brent, vender B=wti)
    cond_largo_raw = valido & vol_suficiente & (s < (m - k_entrada * v))
    # spread caro -> corto el spread
    cond_corto_raw = valido & vol_suficiente & (s > (m + k_entrada * v))

    cerca_media = valido & ((s - m).abs() < 0.2 * v)

    n = len(s)
    entradas_largo = pd.Series(False, index=s.index)
    entradas_corto = pd.Series(False, index=s.index)
    salidas_largo = pd.Series(False, index=s.index)
    salidas_corto = pd.Series(False, index=s.index)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    cond_largo_arr = cond_largo_raw.to_numpy()
    cond_corto_arr = cond_corto_raw.to_numpy()
    cerca_media_arr = cerca_media.to_numpy()
    valido_arr = valido.to_numpy()

    for i in range(n):
        if not valido_arr[i]:
            continue

        if posicion == 1:
            barras_en_posicion += 1
            if cerca_media_arr[i] or barras_en_posicion >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if cerca_media_arr[i] or barras_en_posicion >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

        if posicion == 0:
            if cond_largo_arr[i] and not cond_corto_arr[i]:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif cond_corto_arr[i] and not cond_largo_arr[i]:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto