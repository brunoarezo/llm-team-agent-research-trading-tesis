import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "squeeze_window": (5, 40, "int"),
    "squeeze_pct": (5, 50, "float"),
    "break_mult": (0.05, 1.0, "float"),
    "hold_bars": (4, 80, "int"),
}


def _true_range(df):
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df, squeeze_window, squeeze_pct, break_mult, hold_bars):
    squeeze_window = int(squeeze_window)
    hold_bars = int(hold_bars)

    high = df["high"]
    low = df["low"]
    close = df["close"]

    tr = _true_range(df)
    atr = tr.rolling(squeeze_window, min_periods=squeeze_window).mean()

    # ATR "comprimido": lo que se conoce al cierre de la barra anterior
    # (ventana de squeeze_window barras que terminan en t-1).
    atr_compressed = atr.shift(1)

    # Percentil del ATR comprimido respecto a sus propias últimas 500 lecturas,
    # usando solo información ya conocida (sin centrar, sin mirar adelante).
    lookback = 500

    def _pct_rank(window):
        arr = window.to_numpy()
        last = arr[-1]
        if np.isnan(last):
            return np.nan
        valid = arr[~np.isnan(arr)]
        if valid.size == 0:
            return np.nan
        return (valid <= last).mean() * 100.0

    pct_rank = atr_compressed.rolling(
        lookback, min_periods=max(squeeze_window * 2, 20)
    ).apply(_pct_rank, raw=False)

    # Máximo / mínimo de las squeeze_window barras ANTERIORES a la actual
    # (no incluye la barra en curso): ventana desplazada una barra.
    prior_high = high.rolling(squeeze_window, min_periods=squeeze_window).max().shift(1)
    prior_low = low.rolling(squeeze_window, min_periods=squeeze_window).min().shift(1)

    breakout_level = prior_high + break_mult * atr_compressed

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr"] = atr
    out["atr_compressed"] = atr_compressed
    out["atr_pct_rank"] = pct_rank
    out["prior_high"] = prior_high
    out["prior_low"] = prior_low
    out["breakout_level"] = breakout_level
    out["close"] = close
    return out


def generate_signals(df, squeeze_window, squeeze_pct, break_mult, hold_bars):
    squeeze_window = int(squeeze_window)
    hold_bars = int(hold_bars)

    ind = indicators(df, squeeze_window, squeeze_pct, break_mult, hold_bars)

    compression = ind["atr_pct_rank"] <= squeeze_pct
    breakout = ind["close"] > ind["breakout_level"]
    raw_entry = (compression & breakout).fillna(False).to_numpy()

    prior_low = ind["prior_low"].to_numpy()
    close = ind["close"].to_numpy()
    exit_price_signal = close < prior_low
    exit_price_signal = np.where(np.isnan(prior_low), False, exit_price_signal)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_position = 0

    for i in range(n):
        if in_position:
            bars_in_position += 1
            should_exit = bool(exit_price_signal[i]) or (bars_in_position >= hold_bars)
            if should_exit:
                exits[i] = True
                in_position = False
                bars_in_position = 0
        else:
            if raw_entry[i]:
                entries[i] = True
                in_position = True
                bars_in_position = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits