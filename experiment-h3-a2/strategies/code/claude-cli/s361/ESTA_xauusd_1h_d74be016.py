import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (6, 12, "int"),
    "c_contraccion": (0.5, 1.0, "float"),
    "n_semanas": (4, 16, "int"),
    "hold_bars": (6, 24, "int"),
}


def _week_id(index):
    iso = index.isocalendar()
    return iso["year"].astype(str) + "-W" + iso["week"].astype(str)


def indicators(df, hora_entrada, c_contraccion, n_semanas, hold_bars):
    wk = _week_id(df.index)

    week_high = df["high"].groupby(wk).transform("max")
    week_low = df["low"].groupby(wk).transform("min")
    week_close_mean = df["close"].groupby(wk).transform("mean")

    last_idx_per_week = df.groupby(wk).apply(lambda g: g.index[-1])
    week_id_series = pd.Series(wk, index=df.index)
    is_last_bar_of_week = week_id_series.map(
        lambda w: True
    )
    # marcar, por barra, si es la última barra de su semana
    last_bar_set = set(last_idx_per_week.values)
    is_last_bar = pd.Series(df.index.isin(last_bar_set), index=df.index)

    week_range = week_high - week_low
    week_close_last = df["close"].where(is_last_bar)
    week_close_last = week_close_last.groupby(wk).transform(
        lambda s: s.ffill().bfill()
    )
    # usamos solo el valor correspondiente a la última barra, propagado dentro
    # de la semana para referencia, pero SIEMPRE se usará desplazado una semana
    # al evaluar señales (semana ya cerrada).

    # Tabla a nivel semana (una fila por semana), ordenada cronológicamente
    week_order = pd.Series(wk, index=df.index)
    week_table = pd.DataFrame({
        "week_id": wk,
        "week_high": week_high,
        "week_low": week_low,
        "week_close_mean": week_close_mean,
    }, index=df.index)
    week_summary = week_table.groupby("week_id", sort=False).first()
    week_summary["week_range"] = week_summary["week_high"] - week_summary["week_low"]
    week_summary["week_close_last"] = df["close"].where(is_last_bar).groupby(wk).max()
    # orden cronológico real: usamos el primer timestamp de cada semana
    first_ts_per_week = df.groupby(wk).apply(lambda g: g.index[0])
    week_summary = week_summary.loc[first_ts_per_week.sort_values().index]

    week_summary["avg_range_prev_n"] = week_summary["week_range"].rolling(
        n_semanas, min_periods=n_semanas
    ).mean().shift(1)
    week_summary["range_contracted"] = (
        week_summary["week_range"] < c_contraccion * week_summary["avg_range_prev_n"]
    )
    week_summary["close_below_mean"] = (
        week_summary["week_close_last"] < week_summary["week_close_mean"]
    )
    week_summary["prev_week_low"] = week_summary["week_low"].shift(0)

    # Mapear, para cada barra, los valores de la semana PREVIA (ya cerrada)
    week_order_list = week_summary.index.tolist()
    week_pos = {w: i for i, w in enumerate(week_order_list)}

    def prev_week_field(field):
        vals = week_summary[field].values
        out = np.full(len(df), np.nan, dtype=float)
        wk_arr = wk.values
        for i, w in enumerate(wk_arr):
            pos = week_pos.get(w, None)
            if pos is not None and pos - 1 >= 0:
                out[i] = vals[pos - 1]
        return out

    prev_week_range = prev_week_field("week_range")
    prev_avg_range = prev_week_field("avg_range_prev_n")
    prev_contracted = prev_week_field("range_contracted")
    prev_close_below_mean = prev_week_field("close_below_mean")
    prev_week_low = prev_week_field("week_low")

    out = pd.DataFrame(index=df.index)
    out["week_id"] = wk
    out["is_first_bar_of_week"] = df.index.isin(
        df.groupby(wk).apply(lambda g: g.index[0]).values
    )
    out["day_of_week"] = df.index.dayofweek
    out["hour_utc"] = df.index.hour
    out["prev_week_range"] = prev_week_range
    out["prev_avg_range_n"] = prev_avg_range
    out["prev_week_contracted"] = prev_contracted
    out["prev_week_close_below_mean"] = prev_close_below_mean
    out["prev_week_low"] = prev_week_low

    return out


def generate_signals(df, hora_entrada, c_contraccion, n_semanas, hold_bars):
    ind = indicators(df, hora_entrada, c_contraccion, n_semanas, hold_bars)

    day_of_week = ind["day_of_week"]
    hour_utc = ind["hour_utc"]

    is_entry_day = day_of_week.isin([0, 1])  # lunes y martes
    is_entry_hour = hour_utc == hora_entrada

    contracted = ind["prev_week_contracted"].fillna(False).astype(bool)
    lagged_close = ind["prev_week_close_below_mean"].fillna(False).astype(bool)
    has_history = ind["prev_avg_range_n"].notna()

    entries = (
        is_entry_day
        & is_entry_hour
        & contracted
        & lagged_close
        & has_history
    )
    entries = entries.fillna(False).astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_positions = np.where(entries.values)[0]
    prev_week_low_vals = ind["prev_week_low"].values
    low_vals = df["low"].values

    for pos in entry_positions:
        exit_time_pos = min(pos + hold_bars, n - 1)
        ref_low = prev_week_low_vals[pos]

        early_exit_pos = None
        if not np.isnan(ref_low):
            end_search = min(pos + hold_bars, n - 1)
            for j in range(pos + 1, end_search + 1):
                if low_vals[j] < ref_low:
                    early_exit_pos = j
                    break

        final_pos = early_exit_pos if early_exit_pos is not None else exit_time_pos
        exits.iloc[final_pos] = True

    return entries, exits