import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_inicio_sesion": (9, 17, "int"),
    "hora_entrada": (18, 23, "int"),
    "rango_pct": (0.15, 0.85, "float"),
    "hold_bars": (1, 4, "int"),
    "stop_atr": (0.5, 4.0, "float"),
}


def indicators(df, hora_inicio_sesion, hora_entrada, rango_pct, hold_bars, stop_atr):
    hour = df.index.hour
    in_session = (hour >= hora_inicio_sesion) & (hour <= hora_entrada)
    date = df.index.normalize()

    high_in = df["high"].where(in_session)
    low_in = df["low"].where(in_session)

    run_high = high_in.groupby(date).cummax()
    run_low = low_in.groupby(date).cummin()

    session_range = (run_high - run_low) / df["close"]
    session_range = session_range.where(in_session)

    at_entry_hour = pd.Series(hour == hora_entrada, index=df.index)

    daily_range = session_range.where(at_entry_hour)
    entry_vals = daily_range.dropna()
    threshold_vals = entry_vals.rolling(60, min_periods=20).quantile(rango_pct)

    range_threshold = pd.Series(np.nan, index=df.index)
    range_threshold.loc[threshold_vals.index] = threshold_vals.values

    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14, min_periods=14).mean()

    out = pd.DataFrame(index=df.index)
    out["session_range"] = session_range
    out["range_threshold"] = range_threshold
    out["atr"] = atr
    out["in_session"] = in_session.astype(float)
    out["at_entry_hour"] = at_entry_hour.astype(float)
    return out


def generate_signals(df, hora_inicio_sesion, hora_entrada, rango_pct, hold_bars, stop_atr):
    ind = indicators(df, hora_inicio_sesion, hora_entrada, rango_pct, hold_bars, stop_atr)

    cond = (
        (ind["at_entry_hour"] > 0)
        & ind["session_range"].notna()
        & ind["range_threshold"].notna()
        & (ind["session_range"] < ind["range_threshold"])
    )
    entries = cond.fillna(False)
    exits = pd.Series(False, index=df.index)

    n = len(df)
    low = df["low"].values
    atr_vals = ind["atr"].values
    entry_idx = np.flatnonzero(entries.values)

    for i in entry_idx:
        if math.isnan(atr_vals[i]):
            stop_level = -np.inf
        else:
            stop_level = low[i] - stop_atr * atr_vals[i]

        time_exit_i = min(i + hold_bars, n - 1)
        exit_i = time_exit_i
        j = i + 1
        while j <= time_exit_i:
            if low[j] < stop_level:
                exit_i = j
                break
            j += 1

        exits.iloc[exit_i] = True

    return entries, exits