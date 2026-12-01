import pandas as pd
import numpy as np

PARAM_SPACE = {
    "len_lento": (60, 240, "int"),
    "len_rapido": (5, 30, "int"),
    "lookback_frac": (2, 4, "int"),
    "hold_max": (10, 60, "int"),
}


def indicators(df, len_lento, len_rapido, lookback_frac, hold_max):
    close = df["close"]

    sma_lenta = close.rolling(len_lento, min_periods=len_lento).mean()
    sma_rapida = close.rolling(len_rapido, min_periods=len_rapido).mean()

    lookback = max(1, len_lento // lookback_frac)
    sma_lenta_prev = sma_lenta.shift(lookback)

    regimen_alcista = sma_lenta > sma_lenta_prev
    retroceso_ordinario = close < sma_rapida
    sobre_regimen = close > sma_lenta

    out = pd.DataFrame(index=df.index)
    out["sma_lenta"] = sma_lenta
    out["sma_rapida"] = sma_rapida
    out["sma_lenta_prev"] = sma_lenta_prev
    out["regimen_alcista"] = regimen_alcista.astype(float)
    out["retroceso_ordinario"] = retroceso_ordinario.astype(float)
    out["sobre_regimen"] = sobre_regimen.astype(float)

    return out


def generate_signals(df, len_lento, len_rapido, lookback_frac, hold_max):
    ind = indicators(df, len_lento, len_rapido, lookback_frac, hold_max)
    close = df["close"]

    regimen_alcista = ind["regimen_alcista"] > 0.5
    retroceso_ordinario = ind["retroceso_ordinario"] > 0.5
    sobre_regimen = ind["sobre_regimen"] > 0.5

    entry_cond = (regimen_alcista & retroceso_ordinario & sobre_regimen).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    sma_rapida = ind["sma_rapida"]
    sma_lenta = ind["sma_lenta"]

    in_position = False
    bars_in_trade = 0

    entry_arr = entry_cond.to_numpy()
    close_arr = close.to_numpy()
    sma_rapida_arr = sma_rapida.to_numpy()
    sma_lenta_arr = sma_lenta.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            resolved = (not np.isnan(sma_rapida_arr[i])) and close_arr[i] > sma_rapida_arr[i]
            roto = (not np.isnan(sma_lenta_arr[i])) and close_arr[i] < sma_lenta_arr[i]
            timeout = bars_in_trade >= hold_max
            if resolved or roto or timeout:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
        else:
            if entry_arr[i]:
                if i + 1 < n:
                    entries_arr[i + 1] = True
                    in_position = True
                    bars_in_trade = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits