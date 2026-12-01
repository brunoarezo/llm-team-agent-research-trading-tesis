import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "stop_z": (2.0, 5.0, "float"),
    "max_barras": (10, 60, "int"),
}

_VOL_LOOKBACK = 250
_VOL_DECIL_SUP = 0.9


def _pct_rank_last(arr):
    # Percentil (causal) del último valor de la ventana dentro de esa misma
    # ventana: solo usa datos ya conocidos hasta la barra actual.
    last = arr[-1]
    if np.isnan(last):
        return np.nan
    valid = arr[~np.isnan(arr)]
    if valid.size == 0:
        return np.nan
    return float((valid <= last).mean())


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, stop_z, max_barras):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"].astype(float)
    close_b = df_b.loc[idx, "close"].astype(float)

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(ventana, min_periods=ventana).mean()
    sigma = spread.rolling(ventana, min_periods=ventana).std(ddof=0)
    zscore = (spread - media) / sigma

    min_periods_vol = max(ventana, 30)
    pct_rank_sigma = sigma.rolling(
        _VOL_LOOKBACK, min_periods=min_periods_vol
    ).apply(_pct_rank_last, raw=True)

    out = pd.DataFrame(
        {
            "spread": spread,
            "media_spread": media,
            "sigma_spread": sigma,
            "zscore": zscore,
            "pct_rank_sigma": pct_rank_sigma,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, stop_z, max_barras):
    ind = indicators(
        df_a, df_b, ventana, umbral_entrada, umbral_salida, stop_z, max_barras
    )
    idx = ind.index
    z = ind["zscore"].to_numpy()
    pct_rank = ind["pct_rank_sigma"].to_numpy()
    n = len(idx)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    # 0 = plano, 1 = largo del spread, -1 = corto del spread.
    state = 0
    bars_held = 0

    for i in range(n):
        zi = z[i]
        pi = pct_rank[i]
        if np.isnan(zi) or np.isnan(pi):
            continue  # datos insuficientes todavia: no se decide nada esta barra

        vol_ok = pi < _VOL_DECIL_SUP
        entry_long_cond = (zi < -umbral_entrada) and vol_ok
        entry_short_cond = (zi > umbral_entrada) and vol_ok

        if state == 1:
            # Ya estamos largos del spread: evaluamos salida ANTES/EN la misma
            # barra en que podria abrirse la posicion contraria, para no
            # perder un giro directo de una direccion a la otra.
            bars_held += 1
            reversion = abs(zi) < umbral_salida
            stop_hit = zi <= -stop_z
            time_out = bars_held >= max_barras
            flip_to_short = entry_short_cond

            if reversion or stop_hit or time_out or flip_to_short:
                salidas_largo[i] = True
                state = 0
                bars_held = 0
                if flip_to_short:
                    entradas_corto[i] = True
                    state = -1
                    bars_held = 0
            continue

        if state == -1:
            bars_held += 1
            reversion = abs(zi) < umbral_salida
            stop_hit = zi >= stop_z
            time_out = bars_held >= max_barras
            flip_to_long = entry_long_cond

            if reversion or stop_hit or time_out or flip_to_long:
                salidas_corto[i] = True
                state = 0
                bars_held = 0
                if flip_to_long:
                    entradas_largo[i] = True
                    state = 1
                    bars_held = 0
            continue

        # state == 0 (plano): entry_long_cond y entry_short_cond son
        # mutuamente excluyentes porque umbral_entrada > 0.
        if entry_long_cond:
            entradas_largo[i] = True
            state = 1
            bars_held = 0
        elif entry_short_cond:
            entradas_corto[i] = True
            state = -1
            bars_held = 0

    entradas_largo = pd.Series(entradas_largo, index=idx, name="entradas_largo")
    salidas_largo = pd.Series(salidas_largo, index=idx, name="salidas_largo")
    entradas_corto = pd.Series(entradas_corto, index=idx, name="entradas_corto")
    salidas_corto = pd.Series(salidas_corto, index=idx, name="salidas_corto")

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto