import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (5, 30, "int"),
    "k_rango": (1.2, 3.5, "float"),
    "pos_cierre": (0.4, 0.8, "float"),
    "hold_bars": (3, 20, "int"),
}


def indicators(df, n_atr, k_rango, pos_cierre, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(n_atr, min_periods=n_atr).mean()

    bar_range = high - low
    bar_return = close - close.shift(1)

    rango_norm = bar_range / atr
    pos_en_rango = (close - low) / bar_range.replace(0, np.nan)

    es_choque_bajista = (rango_norm > k_rango) & (bar_return < 0)
    es_choque_valido = es_choque_bajista & (pos_en_rango > pos_cierre)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["bar_range"] = bar_range
    out["bar_return"] = bar_return
    out["rango_norm"] = rango_norm
    out["pos_en_rango"] = pos_en_rango
    out["es_choque_bajista"] = es_choque_bajista
    out["es_choque_valido"] = es_choque_valido
    return out


def generate_signals(df, n_atr, k_rango, pos_cierre, hold_bars):
    ind = indicators(df, n_atr, k_rango, pos_cierre, hold_bars)
    close = df["close"]
    n = len(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    es_choque_valido = ind["es_choque_valido"].to_numpy()
    high_arr = df["high"].to_numpy()
    low_arr = df["low"].to_numpy()
    close_arr = close.to_numpy()

    in_position = False
    entry_idx = -1
    choque_high = np.nan
    choque_low = np.nan
    bars_in_trade = 0

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    i = 0
    while i < n:
        if not in_position:
            # revisar si la barra anterior fue un choque valido -> entrar en apertura de esta barra
            if i > 0 and es_choque_valido[i - 1]:
                entries_arr[i] = True
                in_position = True
                choque_high = high_arr[i - 1]
                choque_low = low_arr[i - 1]
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            objetivo = close_arr[i] > choque_high
            invalidacion = close_arr[i] < choque_low
            tiempo_agotado = bars_in_trade >= hold_bars

            if objetivo or invalidacion or tiempo_agotado:
                exits_arr[i] = True
                in_position = False
                choque_high = np.nan
                choque_low = np.nan
                bars_in_trade = 0
        i += 1

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits