import pandas as pd
import numpy as np

PARAM_SPACE = {
    "rango_n": (5, 60, "int"),
    "ret_max": (0.005, 0.04, "float"),
    "hold_bars": (4, 16, "int"),
    "pct_low": (0.05, 0.35, "float"),
    "pct_high": (0.65, 0.95, "float"),
}


def _session_id(index):
    return pd.Series(index.date, index=index)


def _session_stats(df, sess_id):
    g = df.groupby(sess_id)
    day_high = g["high"].transform("max")
    day_low = g["low"].transform("min")
    day_open = g["open"].transform("first")
    day_close = g["close"].transform("last")
    is_last_bar = sess_id.groupby(sess_id).transform(
        lambda s: pd.Series(np.arange(len(s)) == len(s) - 1, index=s.index)
    )
    return day_high, day_low, day_open, day_close, is_last_bar


def indicators(df, rango_n, ret_max, hold_bars, pct_low, pct_high):
    sess_id = _session_id(df.index)
    day_high, day_low, day_open, day_close, is_last_bar = _session_stats(df, sess_id)

    day_range = day_high - day_low
    close_pos = (day_close - day_low) / day_range.replace(0, np.nan)
    day_ret = day_close / day_open.replace(0, np.nan) - 1.0

    # Serie de un valor por sesión (rango del día), tomada solo en la última
    # barra de cada sesión, para poder calcular una mediana móvil causal
    # sobre sesiones ya cerradas (sin usar la sesión actual todavía en curso).
    range_per_session = day_range.where(is_last_bar)
    range_seq = range_per_session.dropna()
    median_seq = range_seq.rolling(rango_n, min_periods=rango_n).median().shift(1)
    range_median = median_seq.reindex(df.index, method="ffill")

    out = pd.DataFrame(index=df.index)
    out["day_range"] = day_range
    out["day_range_median"] = range_median
    out["close_pos"] = close_pos
    out["day_ret"] = day_ret
    out["is_session_close"] = is_last_bar.astype(bool)
    return out


def generate_signals(df, rango_n, ret_max, hold_bars, pct_low, pct_high):
    ind = indicators(df, rango_n, ret_max, hold_bars, pct_low, pct_high)

    range_ok = ind["day_range"] < ind["day_range_median"]
    close_ok = (ind["close_pos"] >= pct_low) & (ind["close_pos"] <= pct_high)
    ret_ok = ind["day_ret"].abs() < ret_max
    is_close = ind["is_session_close"]

    entries = (is_close & range_ok & close_ok & ret_ok).fillna(False).astype(bool)

    n = len(df)
    entry_idx = np.flatnonzero(entries.to_numpy())
    exit_mask = np.zeros(n, dtype=bool)
    exit_targets = entry_idx + hold_bars
    valid = exit_targets < n
    exit_mask[exit_targets[valid]] = True

    exits = pd.Series(exit_mask, index=df.index, dtype=bool)

    return entries, exits