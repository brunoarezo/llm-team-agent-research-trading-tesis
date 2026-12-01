import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "buffer_bps": (0, 40, "int"),
    "ma_len": (10, 300, "int"),
    "atr_mult": (0.5, 4.0, "float"),
    "hold_bars": (2, 40, "int"),
}


def _session_keys(df):
    # Clave de sesion (fecha calendario) para cada barra intradia.
    return pd.Series(df.index.normalize(), index=df.index)


def indicators(df, buffer_bps, ma_len, atr_mult, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]

    session = _session_keys(df)

    # Maximo/minimo de la sesion en curso (solo con info ya vista dentro del dia).
    day_high_running = high.groupby(session).cummax()
    day_low_running = low.groupby(session).cummin()

    # Maximo/minimo de la sesion COMPLETA, conocido solo al terminar esa sesion.
    daily_high = high.groupby(session).max()
    daily_low = low.groupby(session).min()

    # Se desplaza una sesion hacia adelante: para cada fecha, el pdh/pdl es el
    # de la sesion anterior completa (dato ya cerrado, sin fuga de futuro).
    unique_days = daily_high.index.to_series().sort_values()
    prior_high_map = daily_high.reindex(unique_days).shift(1)
    prior_low_map = daily_low.reindex(unique_days).shift(1)

    pdh = session.map(prior_high_map)
    pdl = session.map(prior_low_map)

    # Apertura de la sesion actual y marca de primera barra del dia.
    session_open = open_.groupby(session).transform("first")
    bar_rank = session.groupby(session).cumcount() if False else None
    bar_rank = df.groupby(session).cumcount()
    is_first_bar = (bar_rank == 0).astype(float)

    sma = close.rolling(window=ma_len, min_periods=ma_len).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=14, min_periods=14).mean()

    gap_ok = (session_open <= pdh).astype(float)
    buffer_level = pdh * (1.0 + buffer_bps / 10000.0)

    out = pd.DataFrame(
        {
            "pdh": pdh,
            "pdl": pdl,
            "session_open": session_open,
            "is_first_bar": is_first_bar,
            "gap_ok": gap_ok,
            "buffer_level": buffer_level,
            "sma": sma,
            "atr": atr,
            "day_high_running": day_high_running,
            "day_low_running": day_low_running,
        },
        index=df.index,
    )
    return out


def generate_signals(df, buffer_bps, ma_len, atr_mult, hold_bars):
    ind = indicators(df, buffer_bps, ma_len, atr_mult, hold_bars)
    close = df["close"]

    pdh = ind["pdh"]
    pdl = ind["pdl"]
    is_first_bar = ind["is_first_bar"]
    gap_ok = ind["gap_ok"]
    buffer_level = ind["buffer_level"]
    sma = ind["sma"]
    atr = ind["atr"]

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0
    max_close_since_entry = -np.inf

    close_vals = close.values
    pdh_vals = pdh.values
    pdl_vals = pdl.values
    first_bar_vals = is_first_bar.values
    gap_ok_vals = gap_ok.values
    buffer_vals = buffer_level.values
    sma_vals = sma.values
    atr_vals = atr.values

    for i in range(n):
        c = close_vals[i]

        if in_position:
            bars_in_trade += 1
            if c > max_close_since_entry:
                max_close_since_entry = c

            trail_stop = (
                max_close_since_entry - atr_mult * atr_vals[i]
                if not math.isnan(atr_vals[i])
                else -np.inf
            )

            stop_hit = c < trail_stop
            below_pdl = (not math.isnan(pdl_vals[i])) and (c < pdl_vals[i])
            time_hit = bars_in_trade >= hold_bars

            if stop_hit or below_pdl or time_hit:
                exits[i] = True
                in_position = False
                bars_in_trade = 0
                max_close_since_entry = -np.inf
            continue

        if math.isnan(pdh_vals[i]) or math.isnan(sma_vals[i]):
            continue
        if first_bar_vals[i] == 1.0:
            continue
        if gap_ok_vals[i] != 1.0:
            continue
        if c <= buffer_vals[i]:
            continue
        if c <= sma_vals[i]:
            continue

        entries[i] = True
        in_position = True
        bars_in_trade = 0
        max_close_since_entry = c

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s