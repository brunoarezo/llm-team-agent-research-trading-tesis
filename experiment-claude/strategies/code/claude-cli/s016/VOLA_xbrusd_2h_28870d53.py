import pandas as pd
import numpy as np

PARAM_SPACE = {
    "window": (100, 400, "int"),
    "pct_threshold": (80.0, 97.0, "float"),
    "close_pos_threshold": (0.10, 0.40, "float"),
    "hold_bars": (4, 16, "int"),
    "stop_mult": (0.2, 1.0, "float"),
}


def indicators(df, window, pct_threshold, close_pos_threshold, hold_bars, stop_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    # Rango verdadero simplificado de la barra (definido en la idea como high-low)
    tr = high - low

    # Cuantil empírico del rango sobre las N barras cerradas más recientes
    # (incluye la barra actual, que ya está cerrada en el momento del cálculo)
    q = pct_threshold / 100.0
    tr_quantile = tr.rolling(window=window, min_periods=window).quantile(q)

    # Posición del cierre dentro de su propio rango: 0 = en el low, 1 = en el high
    rng_safe = tr.replace(0, np.nan)
    close_pos = (close - low) / rng_safe

    # Retorno dentro de la barra (open -> close)
    bar_return = close - open_

    # Condición cruda de "barra de pánico": rango extremo, cierre en la zona baja,
    # y retorno negativo dentro de la barra. Todo calculado sobre la barra ya cerrada.
    raw_entry = (
        (tr > tr_quantile)
        & (close_pos < close_pos_threshold)
        & (bar_return < 0)
    ).fillna(False)

    out = pd.DataFrame(
        {
            "tr": tr,
            "tr_quantile": tr_quantile,
            "close_pos": close_pos,
            "bar_return": bar_return,
            "raw_entry": raw_entry.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, window, pct_threshold, close_pos_threshold, hold_bars, stop_mult):
    ind = indicators(df, window, pct_threshold, close_pos_threshold, hold_bars, stop_mult)
    raw_entry = ind["raw_entry"].astype(bool).values

    high = df["high"].values
    low = df["low"].values
    close = df["close"].values
    n = len(df)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    sig_high = 0.0
    sig_low = 0.0
    sig_range = 0.0
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            stop_level = sig_low - stop_mult * sig_range
            reversal_done = close[i] > sig_high
            time_stop = bars_in_trade >= hold_bars
            hard_stop = close[i] < stop_level
            if reversal_done or time_stop or hard_stop:
                exits[i] = True
                in_position = False
        else:
            if raw_entry[i]:
                entries[i] = True
                in_position = True
                sig_high = high[i]
                sig_low = low[i]
                sig_range = sig_high - sig_low
                bars_in_trade = 0

    return pd.Series(entries, index=df.index), pd.Series(exits, index=df.index)