import pandas as pd
import numpy as np

PARAM_SPACE = {
    "gap_atr": (0.3, 3.0, "float"),
    "n_atr": (5, 40, "int"),
    "hold_bars": (4, 20, "int"),
    "take_frac": (0.1, 1.0, "float"),
    "stop_atr": (0.5, 3.0, "float"),
}


def _daily_context(df, n_atr):
    # Agregados diarios construidos SOLO con datos ya cerrados de cada sesión.
    daily = df.resample("D").agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
    ).dropna(how="any")

    prev_close = daily["close"].shift(1)
    tr = pd.concat(
        [
            daily["high"] - daily["low"],
            (daily["high"] - prev_close).abs(),
            (daily["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr_daily = tr.rolling(n_atr, min_periods=n_atr).mean()
    ma_daily = daily["close"].rolling(n_atr, min_periods=n_atr).mean()

    # Se desplaza una sesión: en la sesión d solo puede usarse info hasta d-1.
    atr_shifted = atr_daily.shift(1)
    ma_shifted = ma_daily.shift(1)
    prev_close_shifted = daily["close"].shift(1)

    return prev_close_shifted, atr_shifted, ma_shifted


def indicators(df, gap_atr, n_atr, hold_bars, take_frac, stop_atr):
    sess_dates = df.index.normalize()

    prev_close_d, atr_d, ma_d = _daily_context(df, n_atr)

    prev_close_map = prev_close_d.reindex(sess_dates)
    atr_map = atr_d.reindex(sess_dates)
    ma_map = ma_d.reindex(sess_dates)

    prev_close_map.index = df.index
    atr_map.index = df.index
    ma_map.index = df.index

    is_first_bar = sess_dates != sess_dates.to_series().shift(1).values

    gap_price = df["open"] - prev_close_map
    gap_threshold = -gap_atr * atr_map

    cond_gap = gap_price < gap_threshold
    cond_ma = prev_close_map > ma_map
    valid = atr_map.notna() & ma_map.notna() & prev_close_map.notna()

    entry_signal = pd.Series(is_first_bar, index=df.index) & cond_gap & cond_ma & valid

    out = pd.DataFrame(index=df.index)
    out["prev_close"] = prev_close_map
    out["atr_daily"] = atr_map
    out["ma_close"] = ma_map
    out["gap_price"] = gap_price
    out["gap_threshold"] = gap_threshold
    out["is_first_bar"] = is_first_bar
    out["entry_signal"] = entry_signal
    return out


def generate_signals(df, gap_atr, n_atr, hold_bars, take_frac, stop_atr):
    ind = indicators(df, gap_atr, n_atr, hold_bars, take_frac, stop_atr)

    entry_signal = ind["entry_signal"].to_numpy()
    is_first_bar = ind["is_first_bar"].to_numpy()
    gap_price = ind["gap_price"].to_numpy()
    atr_daily = ind["atr_daily"].to_numpy()
    close = df["close"].to_numpy()
    low = df["low"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    gap_size = np.nan
    bars_held = 0

    for i in range(n):
        if in_position and is_first_bar[i] and i > 0:
            # Cambio de sesión: forzar salida al cierre de la barra previa.
            exits[i - 1] = True
            in_position = False

        if in_position:
            bars_held += 1

            target = entry_price + take_frac * gap_size
            stop_level = entry_price - stop_atr * entry_atr

            hit_target = close[i] >= target
            hit_stop = low[i] <= stop_level
            hit_time = bars_held >= hold_bars

            if hit_target or hit_stop or hit_time:
                exits[i] = True
                in_position = False

        if (not in_position) and entry_signal[i]:
            entries[i] = True
            in_position = True
            entry_price = close[i]
            entry_atr = atr_daily[i]
            gap_size = abs(gap_price[i])
            bars_held = 0

    if in_position and n > 0:
        exits[n - 1] = True

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits