import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k": (1.0, 4.0, "float"),
    "vol_mult": (1.2, 3.0, "float"),
    "atr_len": (5, 30, "int"),
    "trend_len": (10, 60, "int"),
    "hold_bars": (2, 12, "int"),
}


def indicators(df, k, vol_mult, atr_len, trend_len, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_len).mean()

    bar_return = (close - prev_close) / atr.replace(0, np.nan)

    vol_avg = volume.rolling(20).mean()
    vol_ratio = volume / vol_avg.replace(0, np.nan)

    # Serie diaria de cierres, construida SOLO con barras ya cerradas de cada
    # día. Para no filtrar el cierre del día en curso (que en el DataFrame
    # completo ya contendría barras futuras de ese mismo día), se usa
    # exclusivamente el día anterior: shift(1) sobre la serie diaria.
    daily_close = close.resample("D").last()
    daily_sma_raw = daily_close.rolling(trend_len).mean()

    daily_close_prev = daily_close.shift(1)   # cierre del día anterior, ya cerrado
    daily_sma_prev = daily_sma_raw.shift(1)   # SMA calculada hasta el día anterior

    dates = df.index.normalize()
    daily_close_prev_h = daily_close_prev.reindex(dates)
    daily_sma_prev_h = daily_sma_raw.shift(1).reindex(dates)
    daily_close_prev_h.index = df.index
    daily_sma_prev_h.index = df.index

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["bar_return"] = bar_return
    out["vol_ratio"] = vol_ratio
    out["daily_close_prev"] = daily_close_prev_h
    out["daily_sma"] = daily_sma_prev_h
    return out


def generate_signals(df, k, vol_mult, atr_len, trend_len, hold_bars):
    ind = indicators(df, k, vol_mult, atr_len, trend_len, hold_bars)

    close = df["close"]
    high = df["high"]

    is_down_bar = close < close.shift(1)
    is_capitulation = ind["bar_return"] < -k
    is_high_vol = ind["vol_ratio"] > vol_mult
    is_uptrend = close > ind["daily_sma"]

    entry_cond = (is_down_bar & is_capitulation & is_high_vol & is_uptrend).fillna(False)

    # Última barra de la sesión regular del día: se determina a partir del
    # calendario de timestamps del propio índice (información estructural,
    # no de precios), sin usar shift(-1).
    dates = df.index.normalize()
    ts_series = df.index.to_series()
    last_ts_of_day = ts_series.groupby(dates).transform("max")
    is_last_bar_of_day = (ts_series == last_ts_of_day).to_numpy()

    n = len(df)
    close_vals = close.to_numpy()
    high_vals = high.to_numpy()
    entry_raw = entry_cond.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_pos = False
    entry_high = np.nan
    bars_held = 0

    for i in range(n):
        if in_pos:
            bars_held += 1
            cond_a = close_vals[i] > entry_high
            cond_b = bars_held >= hold_bars
            cond_c = bool(is_last_bar_of_day[i])
            if cond_a or cond_b or cond_c:
                exits[i] = True
                in_pos = False
                entry_high = np.nan
                bars_held = 0
        else:
            if entry_raw[i]:
                entries[i] = True
                in_pos = True
                entry_high = high_vals[i]
                bars_held = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s