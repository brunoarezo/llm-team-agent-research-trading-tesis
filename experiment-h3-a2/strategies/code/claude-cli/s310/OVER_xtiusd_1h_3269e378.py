import pandas as pd
import numpy as np

PARAM_SPACE = {
    "session_close_hour": (14, 22, "int"),
    "range_lookback": (4, 24, "int"),
    "lower_third_thresh": (0.20, 0.45, "float"),
    "hold_bars": (2, 12, "int"),
    "atr_mult_exit": (0.5, 3.0, "float"),
}


def _session_close_mask(df, session_close_hour):
    hours = df.index.hour
    return hours == session_close_hour


def indicators(df, session_close_hour, range_lookback, lower_third_thresh, hold_bars, atr_mult_exit):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]

    bar_return = close / open_ - 1.0

    range_high = high.rolling(range_lookback, min_periods=range_lookback).max()
    range_low = low.rolling(range_lookback, min_periods=range_lookback).min()
    range_span = (range_high - range_low).replace(0.0, np.nan)
    close_pos_in_range = (close - range_low) / range_span

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(range_lookback, min_periods=range_lookback).mean()

    is_session_close_bar = pd.Series(_session_close_mask(df, session_close_hour), index=df.index)

    out = pd.DataFrame({
        "bar_return": bar_return,
        "range_high": range_high,
        "range_low": range_low,
        "close_pos_in_range": close_pos_in_range,
        "atr": atr,
        "is_session_close_bar": is_session_close_bar,
    }, index=df.index)
    return out


def generate_signals(df, session_close_hour, range_lookback, lower_third_thresh, hold_bars, atr_mult_exit):
    ind = indicators(df, session_close_hour, range_lookback, lower_third_thresh, hold_bars, atr_mult_exit)

    close = df["close"]

    # Condiciones evaluadas con datos ya conocidos en la barra actual (barra de cierre de sesion):
    # retorno de la propia barra negativo y posicion en el rango de barras previas cerradas (usa
    # rolling hasta la barra anterior via shift(1) para no incluir la barra actual en el rango).
    close_pos_prev = ind["close_pos_in_range"].shift(1)
    bar_return = ind["bar_return"]
    is_close_bar = ind["is_session_close_bar"]

    entry_condition = (
        is_close_bar
        & (bar_return < 0)
        & (close_pos_prev <= lower_third_thresh)
    )

    entries = entry_condition.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    atr_vals = ind["atr"].to_numpy()
    close_vals = close.to_numpy()

    for i in entry_idx:
        entry_price = close_vals[i]
        atr_at_entry = atr_vals[i]
        target = entry_price + atr_mult_exit * atr_at_entry if not np.isnan(atr_at_entry) else np.inf

        exit_by_time = min(i + hold_bars, n - 1)
        exit_pos = exit_by_time

        for j in range(i + 1, exit_by_time + 1):
            if close_vals[j] >= target:
                exit_pos = j
                break

        exits.iloc[exit_pos] = True

    return entries, exits