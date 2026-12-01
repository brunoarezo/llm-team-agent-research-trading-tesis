import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "k": (0.3, 3.0, "float"),
    "close_pos_threshold": (0.15, 0.5, "float"),
    "hold_bars": (2, 16, "int"),
    "stop_atr": (0.5, 3.0, "float"),
}

ASIA_START_HOUR = 0
ASIA_END_HOUR = 6      # ultima barra asiatica completada (cierra a las 07:00)
EUROPE_START_HOUR = 7  # primera barra europea (apertura a las 07:00)


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def _atr(df, atr_n):
    tr = _true_range(df)
    return tr.rolling(atr_n, min_periods=atr_n).mean()


def _session_stats(df):
    idx = df.index
    hour = idx.hour
    date = idx.date

    is_asia = (hour >= ASIA_START_HOUR) & (hour <= ASIA_END_HOUR)
    is_europe = hour >= EUROPE_START_HOUR

    asia_open = pd.Series(np.nan, index=idx)
    asia_close = pd.Series(np.nan, index=idx)
    asia_high = pd.Series(np.nan, index=idx)
    asia_low = pd.Series(np.nan, index=idx)
    europe_first = pd.Series(False, index=idx)

    open_vals = df["open"].to_numpy()
    high_vals = df["high"].to_numpy()
    low_vals = df["low"].to_numpy()
    close_vals = df["close"].to_numpy()

    for d in pd.unique(date):
        day_mask = date == d
        asia_mask = day_mask & is_asia
        europe_mask = day_mask & is_europe
        if not asia_mask.any() or not europe_mask.any():
            continue

        asia_pos = np.where(asia_mask)[0]
        europe_pos = np.where(europe_mask)[0]

        first_asia_pos = asia_pos[0]
        last_asia_pos = asia_pos[-1]
        first_europe_pos = europe_pos[0]

        # todos estos valores solo usan barras asiaticas ya cerradas, previas
        # a la apertura de la primera barra europea del mismo dia.
        o = open_vals[first_asia_pos]
        c = close_vals[last_asia_pos]
        h = high_vals[asia_pos].max()
        l = low_vals[asia_pos].min()

        ts = idx[first_europe_pos]
        asia_open.loc[ts] = o
        asia_close.loc[ts] = c
        asia_high.loc[ts] = h
        asia_low.loc[ts] = l
        europe_first.loc[ts] = True

    return asia_open, asia_close, asia_high, asia_low, europe_first


def indicators(df, atr_n, k, close_pos_threshold, hold_bars, stop_atr):
    atr = _atr(df, atr_n)
    # informacion conocida en la APERTURA de la barra actual: hasta el cierre
    # de la barra anterior (para la primera barra europea, eso es justo el
    # cierre de la ultima barra asiatica).
    atr_signal = atr.shift(1)
    prev_close = df["close"].shift(1)
    atr_pct_signal = atr_signal / prev_close

    asia_open, asia_close, asia_high, asia_low, europe_first = _session_stats(df)

    asia_range = asia_high - asia_low
    r_asia = asia_close / asia_open - 1.0

    close_pos_in_range = pd.Series(np.nan, index=df.index)
    valid_range = asia_range > 0
    close_pos_in_range[valid_range] = (
        (asia_close[valid_range] - asia_low[valid_range]) / asia_range[valid_range]
    )

    threshold = -k * atr_pct_signal

    out = pd.DataFrame(
        {
            "atr_signal": atr_signal,
            "atr_pct_signal": atr_pct_signal,
            "asia_open": asia_open,
            "asia_close": asia_close,
            "asia_high": asia_high,
            "asia_low": asia_low,
            "r_asia": r_asia,
            "close_pos_in_range": close_pos_in_range,
            "threshold": threshold,
            "europe_first_bar": europe_first.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_n, k, close_pos_threshold, hold_bars, stop_atr):
    ind = indicators(df, atr_n, k, close_pos_threshold, hold_bars, stop_atr)

    is_first_europe = ind["europe_first_bar"] == 1.0
    cond_drop = ind["r_asia"] < ind["threshold"]
    cond_weak_close = ind["close_pos_in_range"] <= close_pos_threshold

    entries = (is_first_europe & cond_drop & cond_weak_close).fillna(False)

    n = len(df)
    exits_arr = np.zeros(n, dtype=bool)

    open_vals = df["open"].to_numpy()
    high_vals = df["high"].to_numpy()
    low_vals = df["low"].to_numpy()
    atr_signal_vals = ind["atr_signal"].to_numpy()
    asia_open_vals = ind["asia_open"].to_numpy()

    entry_positions = np.where(entries.to_numpy())[0]

    for pos in entry_positions:
        atr_at_entry = atr_signal_vals[pos]
        if np.isnan(atr_at_entry):
            continue

        entry_price = open_vals[pos]
        target_price = asia_open_vals[pos]
        stop_price = entry_price - stop_atr * atr_at_entry

        max_pos = min(pos + hold_bars, n - 1)
        exit_pos = None
        for j in range(pos + 1, max_pos + 1):
            hit_stop = low_vals[j] <= stop_price
            hit_target = (not np.isnan(target_price)) and (high_vals[j] >= target_price)
            if hit_stop or hit_target:
                exit_pos = j
                break
        if exit_pos is None:
            exit_pos = max_pos if max_pos > pos else pos + 1
            if exit_pos >= n:
                exit_pos = n - 1

        exits_arr[exit_pos] = True

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits