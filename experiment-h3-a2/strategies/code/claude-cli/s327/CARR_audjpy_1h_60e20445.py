import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_ini": (0, 12, "int"),
    "ventana_horas": (4, 14, "int"),
    "n_corto": (5, 30, "int"),
    "n_largo": (30, 120, "int"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, hora_ini, ventana_horas, n_corto, n_largo, hold_bars):
    close = df["close"]
    open_ = df["open"]

    sma_corto = close.rolling(window=n_corto, min_periods=n_corto).mean()
    sma_largo = close.rolling(window=n_largo, min_periods=n_largo).mean()

    hora = df.index.hour
    hora_fin = (hora_ini + ventana_horas) % 24
    if hora_ini < hora_fin:
        en_ventana = (hora >= hora_ini) & (hora < hora_fin)
    else:
        en_ventana = (hora >= hora_ini) | (hora < hora_fin)
    en_ventana = pd.Series(en_ventana, index=df.index)

    prev_close = close.shift(1)
    prev_open = open_.shift(1)
    retroceso_prev = prev_close < prev_open

    out = pd.DataFrame(index=df.index)
    out["sma_corto"] = sma_corto
    out["sma_largo"] = sma_largo
    out["en_ventana"] = en_ventana
    out["retroceso_prev"] = retroceso_prev
    out["debajo_sma_corto"] = close < sma_corto
    out["regimen_vivo"] = close > sma_largo
    return out


def generate_signals(df, hora_ini, ventana_horas, n_corto, n_largo, hold_bars):
    ind = indicators(df, hora_ini, ventana_horas, n_corto, n_largo, hold_bars)

    entries = (
        ind["en_ventana"]
        & ind["debajo_sma_corto"]
        & ind["retroceso_prev"]
        & ind["regimen_vivo"]
    ).fillna(False)

    close = df["close"]
    sma_corto = ind["sma_corto"]
    cruce_arriba = (close > sma_corto).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    in_position = False
    bars_in_trade = 0

    entries_arr = entries.to_numpy()
    cruce_arr = cruce_arriba.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if bars_in_trade >= hold_bars or cruce_arr[i]:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
                continue
        if not in_position and entries_arr[i]:
            in_position = True
            bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits