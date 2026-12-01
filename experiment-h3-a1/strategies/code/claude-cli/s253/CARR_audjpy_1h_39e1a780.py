import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_tendencia": (5, 30, "int"),
    "n_calma": (3, 20, "int"),
    "k_calma": (0.5, 3.0, "float"),
    "hold_bars": (2, 12, "int"),
    "k_stop": (0.5, 3.0, "float"),
}


def indicators(df, n_tendencia, n_calma, k_calma, hold_bars, k_stop):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    sma = close.rolling(n_tendencia).mean()

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(n_tendencia).mean()

    ret_n_calma = (close - close.shift(n_calma)).abs()

    hora_entrada = df.index.hour
    is_europa = pd.Series(
        (hora_entrada >= 7) & (hora_entrada <= 11), index=df.index
    )

    out = pd.DataFrame(index=df.index)
    out["sma_tendencia"] = sma
    out["atr"] = atr
    out["ret_abs_n_calma"] = ret_n_calma
    out["calma_umbral"] = k_calma * atr
    out["en_ventana_europa"] = is_europa
    return out


def generate_signals(df, n_tendencia, n_calma, k_calma, hold_bars, k_stop):
    close = df["close"]
    ind = indicators(df, n_tendencia, n_calma, k_calma, hold_bars, k_stop)

    sma_prev = ind["sma_tendencia"].shift(1)
    atr_prev = ind["atr"].shift(1)
    ret_prev = ind["ret_abs_n_calma"].shift(1)

    tendencia_alcista = close.shift(1) > sma_prev
    no_desapalancado = ret_prev < (k_calma * atr_prev)

    hora = df.index.hour
    en_ventana_europa = hora.to_series(index=df.index).eq(hora[0]) if False else pd.Series(
        (hora >= 7) & (hora <= 11), index=df.index
    )

    entries_raw = en_ventana_europa & tendencia_alcista & no_desapalancado
    entries_raw = entries_raw.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_price = np.nan
    stop_level = np.nan
    bars_in_trade = 0
    in_position = False

    entries_arr = entries_raw.to_numpy()
    close_arr = close.to_numpy()
    atr_arr = atr_prev.to_numpy()

    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            stop_hit = (not np.isnan(stop_level)) and (close_arr[i] < stop_level)
            time_exit = bars_in_trade >= hold_bars
            if stop_hit or time_exit:
                exits_out[i] = True
                in_position = False
                entry_price = np.nan
                stop_level = np.nan
                bars_in_trade = 0
        else:
            if entries_arr[i]:
                entries_out[i] = True
                in_position = True
                entry_price = close_arr[i]
                atr_val = atr_arr[i]
                if np.isnan(atr_val):
                    stop_level = -np.inf
                else:
                    stop_level = entry_price - k_stop * atr_val
                bars_in_trade = 0

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)

    return entries, exits