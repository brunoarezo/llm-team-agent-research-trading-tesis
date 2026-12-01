import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada": (0, 4, "int"),      # 0=lunes ... 4=viernes
    "hora_entrada": (0, 23, "int"),    # hora de la barra de entrada (hora del día)
    "n_filtro": (10, 100, "int"),      # periodo de la SMA de régimen
    "hold_bars": (2, 48, "int"),       # barras (horas) que se mantiene la posición
    "stop_pct": (0.002, 0.05, "float"),# stop porcentual bajo el precio de entrada
}


def indicators(df, dia_entrada, hora_entrada, n_filtro, hold_bars, stop_pct):
    close = df["close"]

    sma_filtro = close.rolling(window=n_filtro, min_periods=n_filtro).mean()
    close_vs_sma = close - sma_filtro

    dayofweek = pd.Series(df.index.dayofweek, index=df.index).astype(float)
    hour = pd.Series(df.index.hour, index=df.index).astype(float)

    out = pd.DataFrame(
        {
            "sma_filtro": sma_filtro,
            "close_vs_sma": close_vs_sma,
            "dayofweek": dayofweek,
            "hour": hour,
        },
        index=df.index,
    )
    return out


def generate_signals(df, dia_entrada, hora_entrada, n_filtro, hold_bars, stop_pct):
    ind = indicators(df, dia_entrada, hora_entrada, n_filtro, hold_bars, stop_pct)

    close = df["close"].values
    sma = ind["sma_filtro"].values
    dow = ind["dayofweek"].values
    hour = ind["hour"].values

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = 0.0
    bars_since_entry = 0

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            stop_level = entry_price * (1.0 - stop_pct)
            if bars_since_entry >= hold_bars or close[i] < stop_level:
                exits[i] = True
                in_position = False
                bars_since_entry = 0
        else:
            filtro_ok = (not np.isnan(sma[i])) and (close[i] > sma[i])
            if filtro_ok and dow[i] == dia_entrada and hour[i] == hora_entrada:
                entries[i] = True
                in_position = True
                entry_price = close[i]
                bars_since_entry = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits