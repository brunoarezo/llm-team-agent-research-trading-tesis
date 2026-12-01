import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_bar": (1, 8, "int"),
    "exit_bar_from_end": (1, 8, "int"),
    "prev_week_ret_threshold": (-0.05, 0.02, "float"),
    "take_z": (0.5, 4.0, "float"),
    "vol_lookback_weeks": (4, 20, "int"),
}


def _compute(df, entry_bar, exit_bar_from_end, prev_week_ret_threshold, take_z, vol_lookback_weeks):
    close = df["close"]
    open_ = df["open"]

    iso = df.index.isocalendar()
    # Identificador de semana monótono en el tiempo (asume índice ordenado cronológicamente)
    week_id = iso["year"].astype(np.int64) * 100 + iso["week"].astype(np.int64)

    grp = week_id.values
    bar_of_week = pd.Series(np.arange(len(df)), index=df.index)
    bar_of_week = df.groupby(grp).cumcount() + 1
    bar_of_week = pd.Series(bar_of_week.values, index=df.index)

    week_size = df.groupby(grp)["close"].transform("size")
    week_size = pd.Series(week_size.values, index=df.index)
    bar_of_week_from_end = week_size - bar_of_week

    # Tabla semanal: retorno open->close de cada semana (usa solo datos ya cerrados)
    week_open = df.groupby(grp)["open"].transform("first")
    week_close = df.groupby(grp)["close"].transform("last")
    week_open = pd.Series(week_open.values, index=df.index)
    week_close = pd.Series(week_close.values, index=df.index)
    week_return_full = week_close / week_open - 1.0

    # Serie a nivel semana (una fila por semana), ordenada cronológicamente
    week_table = pd.DataFrame({"grp": grp, "week_return": week_return_full.values})
    week_table = week_table.drop_duplicates(subset="grp", keep="last").sort_values("grp")
    week_table = week_table.set_index("grp")

    # Retorno de la semana anterior COMPLETA: shift(1) sobre la serie semanal (no la intradía)
    week_table["prev_week_return"] = week_table["week_return"].shift(1)
    # Volatilidad semanal típica estimada solo con semanas previas ya cerradas
    week_table["vol_est"] = (
        week_table["week_return"].shift(1).rolling(vol_lookback_weeks, min_periods=2).std()
    )

    prev_week_return = pd.Series(grp, index=df.index).map(week_table["prev_week_return"])
    vol_est = pd.Series(grp, index=df.index).map(week_table["vol_est"])

    # Precio de entrada de la semana: se fija en el bar entry_bar y se propaga
    # SOLO hacia adelante en el tiempo dentro de la semana (ffill, sin mirar al futuro)
    entry_marker = close.where(bar_of_week == entry_bar)
    entry_price = df.groupby(grp).apply(
        lambda g: entry_marker.loc[g.index].ffill()
    )
    if isinstance(entry_price.index, pd.MultiIndex):
        entry_price = entry_price.droplevel(0)
    entry_price = entry_price.reindex(df.index)

    ret_since_entry = close / entry_price - 1.0

    out = pd.DataFrame(
        {
            "bar_of_week": bar_of_week,
            "bar_of_week_from_end": bar_of_week_from_end,
            "prev_week_return": prev_week_return,
            "vol_est": vol_est,
            "entry_price": entry_price,
            "ret_since_entry": ret_since_entry,
        },
        index=df.index,
    )

    scheduled_entry = (bar_of_week == entry_bar) & (prev_week_return < prev_week_ret_threshold)

    early_profit_exit = (
        (bar_of_week > entry_bar)
        & vol_est.notna()
        & entry_price.notna()
        & (ret_since_entry >= take_z * vol_est)
    )
    scheduled_exit = bar_of_week_from_end == exit_bar_from_end

    return out, scheduled_entry.fillna(False), (scheduled_exit | early_profit_exit).fillna(False)


def indicators(df, entry_bar, exit_bar_from_end, prev_week_ret_threshold, take_z, vol_lookback_weeks):
    out, _, _ = _compute(
        df, entry_bar, exit_bar_from_end, prev_week_ret_threshold, take_z, vol_lookback_weeks
    )
    return out


def generate_signals(df, entry_bar, exit_bar_from_end, prev_week_ret_threshold, take_z, vol_lookback_weeks):
    _, entries, exits = _compute(
        df, entry_bar, exit_bar_from_end, prev_week_ret_threshold, take_z, vol_lookback_weeks
    )
    entries = entries.astype(bool)
    exits = exits.astype(bool)
    return entries, exits