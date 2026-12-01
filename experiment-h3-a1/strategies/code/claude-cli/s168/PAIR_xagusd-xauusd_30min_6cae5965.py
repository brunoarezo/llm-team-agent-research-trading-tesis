import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback_n": (10, 100, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "hold_max": (5, 60, "int"),
    "act_mult": (1.0, 3.0, "float"),
}


def indicators(df_a, df_b, lookback_n, z_entry, z_exit, hold_max, act_mult):
    # df_a = xagusd (plata), df_b = xauusd (oro)
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a["close"].reindex(idx)
    close_b = df_b["close"].reindex(idx)
    vol_a = df_a["volume"].reindex(idx)

    # Retornos log por barra (solo usan la barra actual y la anterior)
    ret_a = np.log(close_a / close_a.shift(1))
    ret_b = np.log(close_b / close_b.shift(1))

    # Retorno acumulado sobre ventana corta de lookback_n barras (solo pasado)
    cum_ret_a = ret_a.rolling(lookback_n).sum()
    cum_ret_b = ret_b.rolling(lookback_n).sum()

    # Spread = diferencial de retornos acumulados (beta_fixed = 1)
    spread = cum_ret_a - cum_ret_b

    # Media y desviación del spread sobre la misma ventana corta
    spread_mean = spread.rolling(lookback_n).mean()
    spread_std = spread.rolling(lookback_n).std()

    zscore = (spread - spread_mean) / spread_std.replace(0.0, np.nan)

    # Actividad de xagusd relativa a su media de las últimas 100 barras (solo pasado)
    vol_mean_100 = vol_a.rolling(100).mean()
    activity_ratio = vol_a / vol_mean_100.replace(0.0, np.nan)

    out = pd.DataFrame(
        {
            "ret_a": ret_a,
            "ret_b": ret_b,
            "cum_ret_a": cum_ret_a,
            "cum_ret_b": cum_ret_b,
            "spread": spread,
            "spread_mean": spread_mean,
            "spread_std": spread_std,
            "zscore": zscore,
            "activity_ratio": activity_ratio,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, lookback_n, z_entry, z_exit, hold_max, act_mult):
    ind = indicators(df_a, df_b, lookback_n, z_entry, z_exit, hold_max, act_mult)
    idx = ind.index

    z = ind["zscore"].to_numpy()
    act = ind["activity_ratio"].to_numpy()

    n = len(idx)
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    entry_bar = -1

    for i in range(n):
        zi = z[i]
        ai = act[i]
        if np.isnan(zi):
            continue

        if position == 0:
            act_ok = (not np.isnan(ai)) and (ai >= act_mult)
            if act_ok and zi <= -z_entry:
                entradas_largo[i] = True
                position = 1
                entry_bar = i
            elif act_ok and zi >= z_entry:
                entradas_corto[i] = True
                position = -1
                entry_bar = i

        elif position == 1:
            bars_held = i - entry_bar
            if abs(zi) <= z_exit or bars_held >= hold_max:
                salidas_largo[i] = True
                position = 0
                entry_bar = -1

        elif position == -1:
            bars_held = i - entry_bar
            if abs(zi) <= z_exit or bars_held >= hold_max:
                salidas_corto[i] = True
                position = 0
                entry_bar = -1

    entradas_largo = pd.Series(entradas_largo, index=idx, name="entradas_largo")
    salidas_largo = pd.Series(salidas_largo, index=idx, name="salidas_largo")
    entradas_corto = pd.Series(entradas_corto, index=idx, name="entradas_corto")
    salidas_corto = pd.Series(salidas_corto, index=idx, name="salidas_corto")

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto