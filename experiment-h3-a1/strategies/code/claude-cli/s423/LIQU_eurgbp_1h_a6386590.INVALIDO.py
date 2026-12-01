import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_lookback": (24, 200, "int"),
    "caida_sigma": (1.0, 4.0, "float"),
    "pct_actividad": (10, 60, "int"),
    "ma_lookback": (10, 150, "int"),
    "hold_max": (2, 20, "int"),
}


def indicators(df, vol_lookback, caida_sigma, pct_actividad, ma_lookback, hold_max):
    close = df["close"]
    volume = df["volume"]

    # Retorno de la barra cerrada actual.
    ret = close.pct_change()

    # Desviación típica de retornos usando SOLO barras previas a la actual
    # (shift(1) antes del rolling) para no normalizar con información de la
    # propia barra que se está evaluando.
    std_prior = ret.shift(1).rolling(window=vol_lookback, min_periods=vol_lookback).std()

    # Retorno normalizado por esa desviación típica previa.
    ret_norm = ret / std_prior

    # Percentil del volumen de tics de la barra actual frente a su ventana
    # trailing (incluye la barra actual, no información futura).
    vol_rank = volume.rolling(window=vol_lookback, min_periods=vol_lookback).rank(pct=True)

    # Media móvil de referencia de tendencia.
    ma = close.rolling(window=ma_lookback, min_periods=ma_lookback).mean()

    out = pd.DataFrame(
        {
            "ret": ret,
            "std_prior": std_prior,
            "ret_norm": ret_norm,
            "vol_rank": vol_rank,
            "ma": ma,
        },
        index=df.index,
    )
    return out


def generate_signals(df, vol_lookback, caida_sigma, pct_actividad, ma_lookback, hold_max):
    ind = indicators(df, vol_lookback, caida_sigma, pct_actividad, ma_lookback, hold_max)

    close = df["close"]
    pct_thresh = pct_actividad / 100.0

    # Condiciones de entrada en largo:
    # (a) desplazamiento adverso: retorno normalizado muy negativo
    # (b) libro fino: volumen de tics por debajo del percentil de actividad
    # (c) filtro de tendencia: no comprar dentro de una extensión al alza
    cond_a = ind["ret_norm"] < -caida_sigma
    cond_b = ind["vol_rank"] < pct_thresh
    cond_c = close < ind["ma"]

    entries_raw = (cond_a & cond_b & cond_c).fillna(False)

    n = len(df)
    close_vals = close.values

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_since_entry = 0
    ref_close = None

    entries_raw_vals = entries_raw.values

    for i in range(n):
        if not in_position:
            if i >= 1 and entries_raw_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_since_entry = 0
                # Cierre de la barra previa a la entrada: nivel de retroceso.
                ref_close = close_vals[i - 1]
        else:
            bars_since_entry += 1
            retroceso_completado = close_vals[i] > ref_close
            tiempo_agotado = bars_since_entry >= hold_max
            if retroceso_completado or tiempo_agotado:
                exits.iloc[i] = True
                in_position = False
                ref_close = None

    return entries, exits