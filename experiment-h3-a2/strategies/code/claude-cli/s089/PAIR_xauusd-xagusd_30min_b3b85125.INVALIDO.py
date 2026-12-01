import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "anchor_n": (60, 400, "int"),
    "vol_n": (10, 100, "int"),
    "entry_k": (0.5, 3.0, "float"),
    "fast_n": (3, 40, "int"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, anchor_n, vol_n, entry_k, fast_n, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    # log-spread entre los dos metales
    s = np.log(close_a) - np.log(close_b)

    # ancla lenta: media larga del spread (no persigue la deriva reciente)
    anchor_ma = s.rolling(window=anchor_n, min_periods=anchor_n).mean()

    # dislocacion respecto al ancla lenta
    d = s - anchor_ma

    # volatilidad de los incrementos del spread, para escalar el umbral
    ds = s.diff()
    vol = ds.rolling(window=vol_n, min_periods=vol_n).std()

    threshold = entry_k * vol * math.sqrt(anchor_n)

    # cuanto se ha movido el spread en las ultimas fast_n barras
    fast_change = s - s.shift(fast_n)

    out = pd.DataFrame(
        {
            "s": s,
            "anchor_ma": anchor_ma,
            "d": d,
            "vol": vol,
            "threshold": threshold,
            "fast_change": fast_change,
        },
        index=s.index,
    )
    return out


def generate_signals(df_a, df_b, anchor_n, vol_n, entry_k, fast_n, hold_max):
    ind = indicators(df_a, df_b, anchor_n, vol_n, entry_k, fast_n, hold_max)

    idx = ind.index
    d = ind["d"]
    threshold = ind["threshold"]
    fast_change = ind["fast_change"]

    # magnitud de la dislocacion reciente frente a la dislocacion total
    half_ok = fast_change.abs() >= 0.5 * d.abs()

    # spread caro y la subida es reciente (no acumulada): candidato a corto
    raw_short = (d > threshold) & (fast_change > 0) & half_ok
    # spread barato y la bajada es reciente: candidato a largo
    raw_long = (d < -threshold) & (fast_change < 0) & half_ok

    raw_long = raw_long.fillna(False)
    raw_short = raw_short.fillna(False)

    # cruces de cero del spread respecto al ancla, para la salida por reversion
    prev_d = d.shift(1)
    cross_up = (prev_d < 0) & (d >= 0)      # cierra posiciones largas
    cross_down = (prev_d > 0) & (d <= 0)    # cierra posiciones cortas
    cross_up = cross_up.fillna(False)
    cross_down = cross_down.fillna(False)

    n = len(idx)
    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    raw_long_arr = raw_long.to_numpy()
    raw_short_arr = raw_short.to_numpy()
    cross_up_arr = cross_up.to_numpy()
    cross_down_arr = cross_down.to_numpy()

    position = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    bars_held = 0

    for i in range(n):
        exited_this_bar = False

        if position == 1:
            bars_held += 1
            if cross_up_arr[i] or bars_held >= hold_max:
                exits_long[i] = True
                position = 0
                bars_held = 0
                exited_this_bar = True
        elif position == -1:
            bars_held += 1
            if cross_down_arr[i] or bars_held >= hold_max:
                exits_short[i] = True
                position = 0
                bars_held = 0
                exited_this_bar = True

        if position == 0 and not exited_this_bar:
            if raw_long_arr[i]:
                entries_long[i] = True
                position = 1
                bars_held = 0
            elif raw_short_arr[i]:
                entries_short[i] = True
                position = -1
                bars_held = 0

    entradas_largo = pd.Series(entries_long, index=idx)
    salidas_largo = pd.Series(exits_long, index=idx)
    entradas_corto = pd.Series(entries_short, index=idx)
    salidas_corto = pd.Series(exits_short, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto