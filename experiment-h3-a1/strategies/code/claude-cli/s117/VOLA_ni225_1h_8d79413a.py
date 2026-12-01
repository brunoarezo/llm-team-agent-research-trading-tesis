import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_comp": (5, 30, "int"),
    "m_hist": (15, 120, "int"),
    "tol": (0.0, 0.2, "float"),
    "stop_atr": (1.0, 5.0, "float"),
    "hold_max": (10, 150, "int"),
}


def indicators(df, n_comp, m_hist, tol, stop_atr, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    # Rango del canal de n_comp barras (incluye la barra actual, causal)
    range_n = high.rolling(n_comp).max() - low.rolling(n_comp).min()

    # Minimo historico de ese rango en las m_hist barras anteriores (sin incluir t)
    hist_min_range = range_n.shift(1).rolling(m_hist).min()

    # Ratio continuo de compresion: cuanto se acerca el rango actual a su minimo historico
    compression_ratio = range_n / hist_min_range

    # Techo y piso del canal formado por las n_comp barras previas a t (no incluye t)
    high_channel = high.shift(1).rolling(n_comp).max()
    low_channel = low.shift(1).rolling(n_comp).min()

    # ATR causal con el mismo periodo n_comp (mide volatilidad para el trailing stop)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(n_comp).mean()

    compression_flag = (compression_ratio <= (1.0 + tol)).astype(float)

    out = pd.DataFrame(
        {
            "range_n": range_n,
            "hist_min_range": hist_min_range,
            "compression_ratio": compression_ratio,
            "compression_flag": compression_flag,
            "high_channel": high_channel,
            "low_channel": low_channel,
            "atr": atr,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_comp, m_hist, tol, stop_atr, hold_max):
    ind = indicators(df, n_comp, m_hist, tol, stop_atr, hold_max)
    close = df["close"]
    n = len(df)

    # Compresion evaluada en la barra t-1, vista desde t (sin look-ahead)
    compression_prev = ind["compression_flag"].shift(1)

    valid = (
        ind["high_channel"].notna()
        & ind["low_channel"].notna()
        & ind["atr"].notna()
        & compression_prev.notna()
    )

    breakout_cond = (compression_prev == 1.0) & (close > ind["high_channel"]) & valid

    close_vals = close.to_numpy()
    high_channel_vals = ind["high_channel"].to_numpy()
    low_channel_vals = ind["low_channel"].to_numpy()
    atr_vals = ind["atr"].to_numpy()
    breakout_vals = breakout_cond.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = 0.0
    entry_bar = -1
    entry_low_channel = np.nan

    for t in range(n):
        if not in_position:
            if breakout_vals[t]:
                in_position = True
                entry_price = close_vals[t]
                entry_bar = t
                entry_low_channel = low_channel_vals[t]
                entries_arr[t] = True
        else:
            bars_held = t - entry_bar
            atr_t = atr_vals[t]
            stop_level = (
                entry_price - stop_atr * atr_t if not np.isnan(atr_t) else -np.inf
            )

            false_breakout = close_vals[t] < entry_low_channel
            trailing_stop = close_vals[t] < stop_level
            time_stop = bars_held >= hold_max

            if false_breakout or trailing_stop or time_stop:
                exits_arr[t] = True
                in_position = False
                entry_price = 0.0
                entry_bar = -1
                entry_low_channel = np.nan

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits