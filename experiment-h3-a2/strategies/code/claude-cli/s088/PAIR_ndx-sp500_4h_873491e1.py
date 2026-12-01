import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_vol": (10, 50, "int"),      # ventana de volatilidad realizada (barras 4h)
    "n_med": (20, 150, "int"),     # ventana de la mediana móvil del spread de nivel
    "vol_pct": (0.5, 0.95, "float"),  # percentil mínimo de ratio_vol (sobre 500 barras)
    "z_entry": (0.8, 3.0, "float"),   # umbral de entrada en desviaciones del residuo
    "hold_max": (5, 40, "int"),    # barras máximas en posición
}

_PCT_WINDOW = 500
_PCT_MIN_PERIODS = 100
_Z_EXIT = 0.4  # banda de salida fija: |z_spread| < 0.4 (parte del diseño, no libre)


def indicators(df_a, df_b, n_vol, n_med, vol_pct, z_entry, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    ret_a = log_a.diff()
    ret_b = log_b.diff()

    vol_a = ret_a.rolling(n_vol).std()
    vol_b = ret_b.rolling(n_vol).std()
    ratio_vol = vol_a / vol_b

    # percentil del ratio_vol dentro de las últimas 500 barras, sin mirar al futuro:
    # cada ventana termina en la barra actual y el rango se calcula contra ella misma.
    vol_rank = ratio_vol.rolling(_PCT_WINDOW, min_periods=_PCT_MIN_PERIODS).apply(
        lambda x: (x <= x[-1]).mean(), raw=True
    )

    spread = log_a - log_b
    spread_med = spread.rolling(n_med).median()
    spread_std = spread.rolling(n_med).std()
    z_spread = (spread - spread_med) / spread_std

    out = pd.DataFrame(
        {
            "vol_a": vol_a,
            "vol_b": vol_b,
            "ratio_vol": ratio_vol,
            "vol_rank": vol_rank,
            "spread": spread,
            "spread_med": spread_med,
            "spread_std": spread_std,
            "z_spread": z_spread,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, n_vol, n_med, vol_pct, z_entry, hold_max):
    ind = indicators(df_a, df_b, n_vol, n_med, vol_pct, z_entry, hold_max)

    vol_rank = ind["vol_rank"]
    z = ind["z_spread"]

    vol_ok = vol_rank > vol_pct
    raw_long = vol_ok & (z < -z_entry)     # spread barato -> largo el spread
    raw_short = vol_ok & (z > z_entry)     # spread caro -> corto el spread
    exit_cond = z.abs() < _Z_EXIT

    idx = ind.index
    n = len(idx)

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    rl = raw_long.to_numpy()
    rs = raw_short.to_numpy()
    ec = exit_cond.to_numpy()
    valid = (~z.isna().to_numpy()) & (~vol_rank.isna().to_numpy())

    pos = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        if not valid[i]:
            continue
        if pos == 0:
            if rl[i]:
                entries_long[i] = True
                pos = 1
                bars_in_pos = 0
            elif rs[i]:
                entries_short[i] = True
                pos = -1
                bars_in_pos = 0
        elif pos == 1:
            bars_in_pos += 1
            if ec[i] or bars_in_pos >= hold_max:
                exits_long[i] = True
                pos = 0
                bars_in_pos = 0
        elif pos == -1:
            bars_in_pos += 1
            if ec[i] or bars_in_pos >= hold_max:
                exits_short[i] = True
                pos = 0
                bars_in_pos = 0

    entradas_largo = pd.Series(entries_long, index=idx)
    salidas_largo = pd.Series(exits_long, index=idx)
    entradas_corto = pd.Series(entries_short, index=idx)
    salidas_corto = pd.Series(exits_short, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto