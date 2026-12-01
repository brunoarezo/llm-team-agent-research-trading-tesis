import pandas as pd
import numpy as np

PARAM_SPACE = {
    "rv_window": (12, 48, "int"),
    "pctl_window": (250, 800, "int"),
    "pctl_threshold": (60.0, 95.0, "float"),
    "seq_len": (2, 6, "int"),
    "hold_bars": (6, 24, "int"),
}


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


def _rolling_percentile_rank(series, window):
    # Percentil (0-100) del valor actual dentro de la ventana de 'window'
    # barras que terminan en la barra actual (incluida). Solo usa historia
    # pasada, sin mirar hacia adelante.
    def pct_rank(x):
        last = x[-1]
        return 100.0 * (x <= last).sum() / len(x)

    return series.rolling(window=window, min_periods=window).apply(
        pct_rank, raw=True
    )


def indicators(df, rv_window, pctl_window, pctl_threshold, seq_len, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ret = close.pct_change()
    rv = ret.rolling(window=rv_window, min_periods=rv_window).std()
    rv_pctl = _rolling_percentile_rank(rv, pctl_window)

    atr20 = _true_range(df).rolling(window=20, min_periods=20).mean()

    # Secuencia de seq_len cierres descendentes consecutivos.
    down_step = (close.diff() < 0).astype(int)
    down_seq_count = down_step.rolling(window=seq_len, min_periods=seq_len).sum()
    is_down_sequence = down_seq_count == seq_len

    # Posición del cierre dentro del rango de la propia barra (0 = mínimo, 1 = máximo).
    bar_range = (high - low).replace(0, np.nan)
    close_pos_in_range = (close - low) / bar_range

    # Máximo y mínimo de la secuencia de seq_len barras descendentes (incluye la actual).
    seq_high = high.rolling(window=seq_len, min_periods=seq_len).max()
    seq_low = low.rolling(window=seq_len, min_periods=seq_len).min()

    out = pd.DataFrame(
        {
            "rv": rv,
            "rv_pctl": rv_pctl,
            "atr20": atr20,
            "down_seq_count": down_seq_count,
            "close_pos_in_range": close_pos_in_range,
            "seq_high": seq_high,
            "seq_low": seq_low,
        },
        index=df.index,
    )
    return out


def generate_signals(df, rv_window, pctl_window, pctl_threshold, seq_len, hold_bars):
    ind = indicators(df, rv_window, pctl_window, pctl_threshold, seq_len, hold_bars)
    close = df["close"]
    high = df["high"]

    high_vol = ind["rv_pctl"] > pctl_threshold
    down_sequence = ind["down_seq_count"] == seq_len
    close_in_lower_quartile = ind["close_pos_in_range"] <= 0.25

    entries_raw = high_vol & down_sequence & close_in_lower_quartile
    entries_raw = entries_raw.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0
    target_price = np.nan
    stop_price = np.nan

    seq_high_vals = ind["seq_high"].to_numpy()
    seq_low_vals = ind["seq_low"].to_numpy()
    atr_vals = ind["atr20"].to_numpy()
    entries_raw_vals = entries_raw.to_numpy()
    high_vals = high.to_numpy()
    close_vals = close.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            hit_target = high_vals[i] >= target_price
            hit_stop = close_vals[i] <= stop_price
            time_out = bars_in_trade >= hold_bars
            if hit_target or hit_stop or time_out:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
                target_price = np.nan
                stop_price = np.nan
            continue

        if entries_raw_vals[i]:
            sh = seq_high_vals[i]
            sl = seq_low_vals[i]
            atr = atr_vals[i]
            if np.isnan(sh) or np.isnan(sl) or np.isnan(atr):
                continue
            entries_arr[i] = True
            in_position = True
            bars_in_trade = 0
            target_price = sh
            stop_price = sl - 0.5 * atr

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits