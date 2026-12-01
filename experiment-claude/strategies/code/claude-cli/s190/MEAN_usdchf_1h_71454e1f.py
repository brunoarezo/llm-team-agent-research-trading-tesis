import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_impulso": (2, 12, "int"),
    "lookback_vol": (10, 60, "int"),
    "z_entrada": (0.8, 3.0, "float"),
    "act_max": (0.3, 1.2, "float"),
    "hold_max": (5, 50, "int"),
}


def indicators(df, n_impulso, lookback_vol, z_entrada, act_max, hold_max):
    close = df["close"]
    volume = df["volume"]

    # Retorno logarítmico barra a barra (usa solo la barra actual y la anterior)
    log_ret = np.log(close / close.shift(1))

    # Desplazamiento acumulado de las últimas n_impulso barras (ventana cerrada, sin mirar al futuro)
    r = log_ret.rolling(window=n_impulso, min_periods=n_impulso).sum()

    # Volatilidad de referencia de retorno de 1 barra sobre lookback_vol barras
    vol_1bar = log_ret.rolling(window=lookback_vol, min_periods=lookback_vol).std()

    # z-score del impulso acumulado
    zr = r / (vol_1bar * math.sqrt(n_impulso))

    # Actividad de tics relativa: volumen actual vs media móvil de volumen
    vol_ma = volume.rolling(window=lookback_vol, min_periods=lookback_vol).mean()
    act = volume / vol_ma

    # Media móvil de precio usada como objetivo de reversión / salida
    close_ma = close.rolling(window=lookback_vol, min_periods=lookback_vol).mean()

    out = pd.DataFrame(
        {
            "log_ret": log_ret,
            "r": r,
            "vol_1bar": vol_1bar,
            "zr": zr,
            "act": act,
            "close_ma": close_ma,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_impulso, lookback_vol, z_entrada, act_max, hold_max):
    ind = indicators(df, n_impulso, lookback_vol, z_entrada, act_max, hold_max)

    zr = ind["zr"]
    act = ind["act"]
    close_ma = ind["close_ma"]
    close = df["close"]

    raw_entry = (zr < -z_entrada) & (act < act_max)
    raw_entry = raw_entry.fillna(False)

    above_ma = (close > close_ma).fillna(False)

    # Copias explícitas a arrays de numpy (evita escribir sobre vistas de solo lectura de pandas)
    raw_entry_vals = raw_entry.to_numpy(copy=True)
    above_ma_vals = above_ma.to_numpy(copy=True)

    n = len(df)
    entries_list = [False] * n
    exits_list = [False] * n

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries_list[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            if above_ma_vals[i] or bars_in_trade >= hold_max:
                exits_list[i] = True
                in_position = False
                bars_in_trade = 0

    entries = pd.Series(entries_list, index=df.index, dtype=bool)
    exits = pd.Series(exits_list, index=df.index, dtype=bool)

    return entries, exits