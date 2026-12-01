import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (5, 30, "int"),      # barras usadas para el ATR de referencia
    "e": (1.2, 3.0, "float"), # multiplicador de expansion sobre el ATR
    "p": (3, 20, "int"),      # ventana de barras para detectar el barrido de liquidez
    "h": (3, 8, "int"),       # barras de tenencia maxima tras la entrada
}


def indicators(df, n, e, p, h):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # ATR calculado SOLO con las n barras cerradas ANTERIORES a la actual
    atr_n = tr.rolling(n).mean().shift(1)

    tr_atr_ratio = tr / atr_n

    # minimo de las ultimas p barras cerradas, incluyendo la propia barra
    rolling_low_min = low.rolling(p).min()

    bar_range = (high - low).replace(0, np.nan)
    close_position = (close - low) / bar_range  # 0 = extremo bajo, 1 = extremo alto

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr_n"] = atr_n
    out["tr_atr_ratio"] = tr_atr_ratio
    out["expansion_threshold"] = e * atr_n
    out["rolling_low_min"] = rolling_low_min
    out["close_position"] = close_position
    return out


def generate_signals(df, n, e, p, h):
    ind = indicators(df, n, e, p, h)

    high = df["high"].values
    low = df["low"].values
    close = df["close"].values

    tr = ind["tr"].values
    atr_n = ind["atr_n"].values
    rolling_low_min = ind["rolling_low_min"].values
    close_position = ind["close_position"].values

    n_bars = len(df)

    valid = ~(np.isnan(atr_n) | np.isnan(rolling_low_min) | np.isnan(close_position))

    is_expansion = np.where(valid, tr > (e * atr_n), False)
    is_sweep = np.where(valid, low <= rolling_low_min, False)
    is_absorbed = np.where(valid, close_position > 0.66, False)

    condition_signal = is_expansion & is_sweep & is_absorbed  # evaluada en la barra t (cerrada)

    # la entrada ocurre en la APERTURA de la barra siguiente (t+1) -> desplazamos hacia adelante
    entries_raw = np.zeros(n_bars, dtype=bool)
    entries_raw[1:] = condition_signal[:-1]

    entries_final = np.zeros(n_bars, dtype=bool)
    exits_final = np.zeros(n_bars, dtype=bool)

    in_position = False
    target = np.nan
    stop = np.nan
    bars_in_trade = 0

    for i in range(n_bars):
        if in_position:
            bars_in_trade += 1
            exit_now = False
            if high[i] > target:
                exit_now = True
            elif close[i] < stop:
                exit_now = True
            elif bars_in_trade >= h:
                exit_now = True
            if exit_now:
                exits_final[i] = True
                in_position = False
        else:
            if entries_raw[i] and i >= 1:
                entries_final[i] = True
                in_position = True
                bars_in_trade = 0
                # referencias de la barra senal (t = i-1): high/low ya cerrados y conocidos
                target = high[i - 1]
                stop = low[i - 1]

    entries = pd.Series(entries_final, index=df.index)
    exits = pd.Series(exits_final, index=df.index)

    return entries, exits