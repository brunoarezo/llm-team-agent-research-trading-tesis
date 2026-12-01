import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (20, 150, "int"),
    "squeeze_pct": (0.1, 0.9, "float"),
    "atr_mult_trail": (1.0, 5.0, "float"),
    "max_hold": (10, 100, "int"),
}


def indicators(df, lookback, squeeze_pct, atr_mult_trail, max_hold):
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

    atr = tr.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()

    # Percentil rolling del ATR actual respecto a las ultimas 200 lecturas,
    # calculado solo con informacion pasada (incluye la barra actual, nada futuro).
    def rolling_rank_pct(x):
        if np.isnan(x[-1]):
            return np.nan
        valid = x[~np.isnan(x)]
        if len(valid) < 10:
            return np.nan
        current = valid[-1]
        return (valid <= current).sum() / len(valid)

    atr_pct_rank = atr.rolling(window=200, min_periods=10).apply(
        rolling_rank_pct, raw=True
    )

    # Maximo de las ultimas `lookback` barras, excluyendo la barra actual
    # (shift(1) antes de la ventana rolling evita usar el propio cierre/high actual).
    rolling_high = high.shift(1).rolling(window=lookback, min_periods=lookback).max()

    dist_to_breakout = close - rolling_high

    out = pd.DataFrame(
        {
            "atr": atr,
            "atr_pct_rank": atr_pct_rank,
            "rolling_high": rolling_high,
            "dist_to_breakout": dist_to_breakout,
            "squeeze_threshold": pd.Series(squeeze_pct, index=df.index),
        },
        index=df.index,
    )
    return out


def generate_signals(df, lookback, squeeze_pct, atr_mult_trail, max_hold):
    ind = indicators(df, lookback, squeeze_pct, atr_mult_trail, max_hold)
    close = df["close"]

    atr = ind["atr"]
    atr_pct_rank = ind["atr_pct_rank"]
    rolling_high = ind["rolling_high"]

    compressed = atr_pct_rank <= squeeze_pct
    breakout = close > rolling_high

    raw_entry = compressed & breakout & atr.notna() & rolling_high.notna()

    # Entrada efectiva en la barra siguiente a la senal (sin usar datos futuros:
    # la senal del dia t se conoce al cierre de t, se ejecuta en t+1).
    entry_signal = raw_entry.shift(1).fillna(False).astype(bool)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0
    peak_close = -np.inf

    close_vals = close.to_numpy()
    atr_vals = atr.to_numpy()
    entry_sig_vals = entry_signal.to_numpy()

    for i in range(n):
        if not in_position:
            if entry_sig_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0
                peak_close = close_vals[i]
            continue

        # ya en posicion: actualizar contador, pico de cierre y chequear salidas
        bars_in_trade += 1
        if close_vals[i] > peak_close:
            peak_close = close_vals[i]

        current_atr = atr_vals[i]
        trail_stop_hit = False
        if not np.isnan(current_atr):
            trail_level = peak_close - atr_mult_trail * current_atr
            if close_vals[i] < trail_level:
                trail_stop_hit = True

        time_stop_hit = bars_in_trade >= max_hold

        if trail_stop_hit or time_stop_hit:
            exits.iloc[i] = True
            in_position = False
            bars_in_trade = 0
            peak_close = -np.inf

    return entries, exits