import pandas as pd

PARAM_SPACE = {
    "entry_hour": (0, 23, "int"),
    "exit_hour": (0, 23, "int"),
    "atr_n": (5, 40, "int"),
    "calm_mult": (0.3, 2.0, "float"),
}


def _session_realized_range(df):
    day_key = df.index.normalize()
    day_high_cummax = df.groupby(day_key)["high"].cummax()
    day_low_cummin = df.groupby(day_key)["low"].cummin()
    day_high_prev = day_high_cummax.groupby(day_key).shift(1)
    day_low_prev = day_low_cummin.groupby(day_key).shift(1)
    return day_high_prev - day_low_prev


def indicators(df, entry_hour, exit_hour, atr_n, calm_mult):
    realized_range = _session_realized_range(df)
    is_entry_bar = df.index.hour == entry_hour

    entry_only = realized_range[is_entry_bar]
    avg_at_entry = entry_only.shift(1).rolling(atr_n, min_periods=atr_n).mean()

    session_avg_range = avg_at_entry.reindex(df.index).ffill()
    session_realized_range = entry_only.reindex(df.index).ffill()
    calm_ratio = session_realized_range / session_avg_range

    out = pd.DataFrame(index=df.index)
    out["session_realized_range"] = session_realized_range
    out["session_avg_range"] = session_avg_range
    out["calm_ratio"] = calm_ratio
    return out


def generate_signals(df, entry_hour, exit_hour, atr_n, calm_mult):
    ind = indicators(df, entry_hour, exit_hour, atr_n, calm_mult)

    is_entry_bar = pd.Series(df.index.hour == entry_hour, index=df.index)
    is_exit_bar = pd.Series(df.index.hour == exit_hour, index=df.index)

    has_history = ind["session_avg_range"].notna()
    calm_ok = ind["session_realized_range"] < (calm_mult * ind["session_avg_range"])

    entries = (is_entry_bar & has_history & calm_ok).fillna(False).astype(bool)
    exits = is_exit_bar.fillna(False).astype(bool)

    return entries, exits