import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dow_target": (0, 1, "int"),
    "hold_bars": (1, 6, "int"),
    "lower_half_thresh": (0.3, 0.7, "float"),
    "min_gap_pct": (0.0, 1.0, "float"),
}


def _prev_day_stats(df):
    """Para cada barra, calcula estadísticos del día hábil ANTERIOR ya
    cerrado: retorno cierre-a-cierre y posición relativa del cierre dentro
    del rango (high-low) de ese día previo. Todo se calcula usando solo
    datos de días completos anteriores al día de la barra actual, por lo
    que no hay fuga de información intradía."""
    dates = df.index.normalize()

    daily_close = df["close"].groupby(dates).last()
    daily_high = df["high"].groupby(dates).max()
    daily_low = df["low"].groupby(dates).min()

    daily_close_prev = daily_close.shift(1)
    daily_ret = (daily_close - daily_close_prev) / daily_close_prev

    daily_range = (daily_high - daily_low).replace(0, np.nan)
    close_pos_in_range = (daily_close - daily_low) / daily_range

    # Estos valores corresponden al día D; para usarlos como "día previo
    # completo" en la barra del día D+1, se desplazan un día hacia adelante
    # en el índice diario (equivalente a mirar hacia atrás desde D+1).
    prev_day_ret = daily_ret.shift(1)
    prev_day_close_pos = close_pos_in_range.shift(1)
    prev_day_close_level = daily_close.shift(1)

    prev_day_ret_per_bar = prev_day_ret.reindex(dates).to_numpy()
    prev_day_close_pos_per_bar = prev_day_close_pos.reindex(dates).to_numpy()
    prev_day_close_level_per_bar = prev_day_close_level.reindex(dates).to_numpy()

    return (
        pd.Series(prev_day_ret_per_bar, index=df.index),
        pd.Series(prev_day_close_pos_per_bar, index=df.index),
        pd.Series(prev_day_close_level_per_bar, index=df.index),
    )


def _first_bar_of_day_mask(df):
    dates = df.index.normalize()
    dates_series = pd.Series(dates, index=df.index)
    return dates_series != dates_series.shift(1)


def indicators(df, dow_target, hold_bars, lower_half_thresh, min_gap_pct):
    prev_day_ret, prev_day_close_pos, prev_day_close_level = _prev_day_stats(df)
    is_first_bar = _first_bar_of_day_mask(df)
    dow = pd.Series(df.index.dayofweek, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["prev_day_return"] = prev_day_ret
    out["prev_day_close_pos_in_range"] = prev_day_close_pos
    out["prev_day_close_level"] = prev_day_close_level
    out["day_of_week"] = dow.astype(float)
    out["is_first_bar_of_day"] = is_first_bar.astype(float)
    out["gap_pct"] = ((df["close"] - prev_day_close_level) / prev_day_close_level).abs()
    return out


def generate_signals(df, dow_target, hold_bars, lower_half_thresh, min_gap_pct):
    ind = indicators(df, dow_target, hold_bars, lower_half_thresh, min_gap_pct)

    dow = ind["day_of_week"]
    is_first_bar = ind["is_first_bar_of_day"] > 0.5
    prev_ret = ind["prev_day_return"]
    prev_close_pos = ind["prev_day_close_pos_in_range"]
    gap_pct = ind["gap_pct"]

    valid = prev_ret.notna() & prev_close_pos.notna()

    entry_condition = (
        valid
        & is_first_bar
        & (dow == float(dow_target))
        & (prev_ret < 0)
        & (prev_close_pos <= lower_half_thresh)
        & (gap_pct >= (min_gap_pct / 100.0))
    )

    entries = entry_condition.fillna(False)

    n = len(df)
    dates = df.index.normalize()
    dates_arr = dates.to_numpy()
    exit_flags = np.zeros(n, dtype=bool)

    entry_idx = np.flatnonzero(entries.to_numpy())
    prev_close_level = ind["prev_day_close_level"].to_numpy()
    close_arr = df["close"].to_numpy()

    for i in entry_idx:
        entry_date = dates_arr[i]
        target_j = min(i + hold_bars, n - 1)
        exit_j = None
        for j in range(i + 1, n):
            if dates_arr[j] != entry_date:
                # no mantener overnight: salir en la ultima barra del mismo dia
                exit_j = j - 1 if j - 1 > i else j
                break
            reached_prev_close = (
                not np.isnan(prev_close_level[i])
                and close_arr[j] >= prev_close_level[i]
            )
            if j >= target_j or reached_prev_close:
                exit_j = j
                break
        if exit_j is None:
            exit_j = n - 1
        exit_j = max(exit_j, i)
        exit_flags[exit_j] = True

    exits = pd.Series(exit_flags, index=df.index)

    return entries, exits