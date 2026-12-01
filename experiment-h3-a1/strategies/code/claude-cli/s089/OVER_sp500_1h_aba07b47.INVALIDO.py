import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre": (14, 23, "int"),
    "atr_n": (5, 30, "int"),
    "k_atr": (0.3, 2.5, "float"),
    "rango_mult": (0.3, 2.5, "float"),
    "hold_bars": (5, 30, "int"),
}


def _session_series(df, hora_cierre, atr_n):
    date_key = df.index.normalize()

    day_open = df.groupby(date_key)["open"].transform("first")
    day_high_cum = df.groupby(date_key)["high"].cummax()
    day_low_cum = df.groupby(date_key)["low"].cummin()

    session_return = (df["close"] - day_open) / day_open
    day_range_cum = day_high_cum - day_low_cum

    is_close_bar = pd.Series(df.index.hour == hora_cierre, index=df.index)

    tmp = pd.DataFrame({"date": date_key, "range": day_range_cum}, index=df.index)
    close_only = tmp.loc[is_close_bar].groupby("date")["range"].last()

    daily_atr = close_only.rolling(atr_n, min_periods=atr_n).mean().shift(1)
    daily_median_range = close_only.rolling(atr_n, min_periods=atr_n).median().shift(1)

    date_series = pd.Series(date_key, index=df.index)
    atr_full = date_series.map(daily_atr)
    median_range_full = date_series.map(daily_median_range)

    return session_return, day_range_cum, atr_full, median_range_full, is_close_bar


def indicators(df, hora_cierre, atr_n, k_atr, rango_mult, hold_bars):
    session_return, day_range_cum, atr_full, median_range_full, is_close_bar = _session_series(
        df, hora_cierre, atr_n
    )

    out = pd.DataFrame(index=df.index)
    out["session_return"] = session_return
    out["day_range_cum"] = day_range_cum
    out["atr_ref"] = atr_full
    out["median_range_ref"] = median_range_full
    out["return_vs_atr"] = session_return.abs() / (k_atr * atr_full)
    out["range_vs_median"] = day_range_cum / (rango_mult * median_range_full)
    out["is_close_bar"] = is_close_bar.astype(float)
    return out


def generate_signals(df, hora_cierre, atr_n, k_atr, rango_mult, hold_bars):
    session_return, day_range_cum, atr_full, median_range_full, is_close_bar = _session_series(
        df, hora_cierre, atr_n
    )

    calm_return = session_return.abs() < (k_atr * atr_full)
    calm_range = day_range_cum < (rango_mult * median_range_full)

    entries = is_close_bar & calm_return & calm_range & atr_full.notna() & median_range_full.notna()
    entries = entries.fillna(False)

    n = len(df)
    entry_positions = np.flatnonzero(entries.to_numpy())
    exit_positions = entry_positions + hold_bars
    valid = exit_positions < n
    exit_positions = exit_positions[valid]

    exits = pd.Series(False, index=df.index)
    if len(exit_positions) > 0:
        exits.iloc[exit_positions] = True

    return entries, exits