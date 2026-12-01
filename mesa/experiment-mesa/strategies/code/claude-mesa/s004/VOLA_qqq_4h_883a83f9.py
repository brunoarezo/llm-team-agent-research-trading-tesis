import pandas as pd
import numpy as np

PARAM_SPACE = {
    "open_rng_mult": (0.5, 2.5, "float"),
    "exp_mult": (0.8, 3.5, "float"),
    "hold_max": (2, 15, "int"),
}


def indicators(df, open_rng_mult, exp_mult, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    bar_range = high - low
    # mediana de las 50 barras ANTERIORES a la actual (sin incluir la barra en curso)
    median_range_50 = bar_range.shift(1).rolling(window=50, min_periods=50).median()

    hour = pd.Series(df.index.hour, index=df.index)
    session_id = pd.Series(df.index.normalize(), index=df.index)

    is_open_bar = hour == 12
    open_bar_range = bar_range.where(is_open_bar)
    open_bar_high = high.where(is_open_bar)
    open_bar_median = median_range_50.where(is_open_bar)

    # se propagan hacia adelante DENTRO de cada sesion: la barra de hora 12
    # ya esta cerrada cuando llegan las barras de hora 16 y 20, no hay fuga de futuro
    open_bar_range_session = open_bar_range.groupby(session_id).ffill()
    open_bar_high_session = open_bar_high.groupby(session_id).ffill()
    open_bar_median_session = open_bar_median.groupby(session_id).ffill()

    expansion_threshold = exp_mult * median_range_50

    out = pd.DataFrame(index=df.index)
    out["bar_range"] = bar_range
    out["median_range_50"] = median_range_50
    out["open_bar_range_session"] = open_bar_range_session
    out["open_bar_high_session"] = open_bar_high_session
    out["open_bar_median_session"] = open_bar_median_session
    out["open_rng_threshold"] = open_rng_mult * open_bar_median_session
    out["expansion_threshold"] = expansion_threshold
    out["hold_max_bars"] = float(hold_max)
    return out


def generate_signals(df, open_rng_mult, exp_mult, hold_max):
    ind = indicators(df, open_rng_mult, exp_mult, hold_max)

    high = df["high"]
    low = df["low"]
    close = df["close"]

    hour = pd.Series(df.index.hour, index=df.index)
    session_id = df.index.normalize()

    has_open_bar = ind["open_bar_high_session"].notna() & ind["open_bar_median_session"].notna()
    contracted = ind["open_bar_range_session"] <= ind["open_rng_threshold"]
    breakout = close > ind["open_bar_high_session"]
    entry_hour_ok = hour.isin([16, 20])

    candidate = (contracted & breakout & entry_hour_ok & has_open_bar).to_numpy()

    bar_range = ind["bar_range"].to_numpy()
    expansion_threshold = ind["expansion_threshold"].to_numpy()
    close_arr = close.to_numpy()
    low_arr = low.to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_bar_low = np.nan
    entry_price = np.nan
    bars_in_trade = 0
    taken_sessions = set()

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            c = close_arr[i]

            stop_hit = c < entry_bar_low

            thr = expansion_threshold[i]
            target_hit = (not np.isnan(thr)) and (bar_range[i] >= thr) and (c > entry_price)

            time_hit = bars_in_trade >= hold_max

            if stop_hit or target_hit or time_hit:
                exits[i] = True
                in_position = False
                entry_bar_low = np.nan
                entry_price = np.nan
                bars_in_trade = 0
        else:
            if candidate[i]:
                sess = session_id[i]
                if sess not in taken_sessions:
                    entries[i] = True
                    in_position = True
                    entry_bar_low = low_arr[i]
                    entry_price = close_arr[i]
                    bars_in_trade = 0
                    taken_sessions.add(sess)

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits