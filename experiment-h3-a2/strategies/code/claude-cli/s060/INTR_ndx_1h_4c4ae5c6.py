import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_corte": (6, 13, "int"),
    "k": (0.3, 3.0, "float"),
    "atr_n": (5, 30, "int"),
    "hold_bars": (1, 10, "int"),
}


def indicators(df, hora_corte, k, atr_n, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    # --- ATR (Average True Range), sin usar información futura ---
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()
    atr_pct = atr / close

    # --- Apertura del día (referencia del tramo europeo) ---
    day_key = df.index.date
    day_open = pd.Series(open_.values, index=df.index).groupby(day_key).transform("first")

    # --- Retorno acumulado intradía desde la apertura del día hasta la barra actual ---
    ret_intraday = close / day_open - 1.0

    # --- Umbral de fuerza en base al ATR ---
    threshold = k * atr_pct

    # --- Marca de la barra que cierra la ventana europea ---
    hour_of_bar = pd.Series(df.index.hour, index=df.index)
    is_cutoff_bar = (hour_of_bar == hora_corte).astype(int)

    diff = ret_intraday - threshold

    out = pd.DataFrame(
        {
            "atr": atr,
            "atr_pct": atr_pct,
            "day_open": day_open,
            "ret_intraday": ret_intraday,
            "threshold": threshold,
            "diff": diff,
            "is_cutoff_bar": is_cutoff_bar,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_corte, k, atr_n, hold_bars):
    ind = indicators(df, hora_corte, k, atr_n, hold_bars)

    condition = (
        (ind["is_cutoff_bar"] == 1)
        & (ind["ret_intraday"] > 0)
        & (ind["diff"] > 0)
    ).fillna(False)

    # La entrada se ejecuta en la barra siguiente a la barra de señal (ya cerrada)
    entries_raw = condition.shift(1).fillna(False).astype(bool)

    n = len(df)
    low_vals = df["low"].values

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = None
    signal_low = None

    for i in range(n):
        if in_position:
            hit_stop = low_vals[i] < signal_low
            hit_time = (i - entry_idx) >= hold_bars
            if hit_stop or hit_time:
                exits.iloc[i] = True
                in_position = False

        if not in_position and entries_raw.iloc[i] and i > 0:
            entries.iloc[i] = True
            in_position = True
            entry_idx = i
            signal_low = low_vals[i - 1]

    return entries, exits