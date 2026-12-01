import pandas as pd
import numpy as np

PARAM_SPACE = {
    "prior_week_ret_max": (-0.03, 0.01, "float"),
    "hold_bars": (2, 10, "int"),
    "entry_bar_idx": (0, 2, "int"),
}


def _weekly_friday_close(df):
    """Para cada barra, devuelve el close del último viernes cerrado
    (barra con weekday==4 cuyo día ya terminó, es decir, estrictamente
    anterior al día de la barra actual) y el close del viernes anterior
    a ese. Solo usa información pasada."""
    idx = df.index
    weekday = idx.weekday
    day = idx.normalize()

    # Serie de closes diarios: último close observado por día (sin usar futuro)
    close = df["close"]

    # Marca de "es viernes" por barra
    is_friday = weekday == 4

    # Para cada barra, el close de viernes vigente = el close de la última
    # barra de viernes de un día ESTRICTAMENTE anterior al día actual.
    friday_close_raw = close.where(is_friday)
    # Propagar hacia adelante el último valor de cierre de viernes conocido
    friday_close_ffill = friday_close_raw.ffill()

    # Para evitar usar el viernes de la semana en curso (si la barra actual
    # es del mismo día que un viernes todavía no cerrado), desplazamos por día:
    # construimos una serie diaria con el close final de cada viernes y la
    # reindexamos con shift de un día de calendario via merge_asof manual.
    df_days = pd.DataFrame({"day": day, "is_friday": is_friday, "close": close})
    # Último close de cada día (asumiendo barras intradía, el último de cada día)
    daily_last_close = df_days.groupby("day")["close"].last()
    daily_is_friday = df_days.groupby("day")["is_friday"].max()

    friday_days = daily_last_close.index[daily_is_friday.astype(bool)]
    friday_series = daily_last_close.loc[friday_days]  # close final de cada viernes, indexado por día

    # Para cada día de la barra, el viernes "cerrado" más reciente es el mayor
    # friday_day < día_actual
    friday_series_sorted = friday_series.sort_index()
    all_days = day.unique()
    all_days_sorted = np.sort(all_days)

    # mapeo día -> último viernes cerrado y el anterior a ese
    last_closed_friday = pd.Series(index=all_days_sorted, dtype="float64")
    prev_closed_friday = pd.Series(index=all_days_sorted, dtype="float64")

    fdays = friday_series_sorted.index.values
    fvals = friday_series_sorted.values

    for d in all_days_sorted:
        # viernes estrictamente anteriores al día d
        mask = fdays < d
        prior = fvals[mask]
        if len(prior) >= 1:
            last_closed_friday[d] = prior[-1]
        if len(prior) >= 2:
            prev_closed_friday[d] = prior[-2]

    last_map = last_closed_friday.reindex(day.values).values
    prev_map = prev_closed_friday.reindex(day.values).values

    last_friday_close = pd.Series(last_map, index=idx)
    prev_friday_close = pd.Series(prev_map, index=idx)

    return last_friday_close, prev_friday_close


def _prior_week_return(df):
    last_friday_close, prev_friday_close = _weekly_friday_close(df)
    prior_week_ret = (last_friday_close / prev_friday_close) - 1.0
    return prior_week_ret


def _monday_entry_bar_flag(df, entry_bar_idx):
    """Marca True en la (entry_bar_idx)-ésima barra de 4h de cada lunes
    (contando desde 0 en la primera barra intradía del lunes)."""
    idx = df.index
    weekday = idx.weekday
    day = idx.normalize()

    is_monday = weekday == 0
    df_pos = pd.DataFrame({"day": day, "is_monday": is_monday})
    # posición de la barra dentro de cada día
    bar_pos_in_day = df_pos.groupby("day").cumcount()

    flag = is_monday & (bar_pos_in_day.values == entry_bar_idx)
    return pd.Series(flag, index=idx)


def indicators(df, prior_week_ret_max, hold_bars, entry_bar_idx):
    prior_week_ret = _prior_week_return(df)
    monday_entry_flag = _monday_entry_bar_flag(df, entry_bar_idx).astype(float)

    out = pd.DataFrame(index=df.index)
    out["prior_week_ret"] = prior_week_ret
    out["monday_entry_flag"] = monday_entry_flag
    out["ret_below_threshold"] = (prior_week_ret <= prior_week_ret_max).astype(float)
    return out


def generate_signals(df, prior_week_ret_max, hold_bars, entry_bar_idx):
    ind = indicators(df, prior_week_ret_max, hold_bars, entry_bar_idx)

    prior_week_ret = ind["prior_week_ret"]
    is_entry_bar = ind["monday_entry_flag"] >= 0.5

    valid_ret = prior_week_ret.notna()
    cond_ret = prior_week_ret <= prior_week_ret_max

    entries = (is_entry_bar & valid_ret & cond_ret).fillna(False)
    entries = entries.astype(bool)

    n = len(df)
    entry_positions = np.flatnonzero(entries.values)
    exits = pd.Series(False, index=df.index)

    for pos in entry_positions:
        exit_pos = pos + hold_bars
        if exit_pos < n:
            exits.iloc[exit_pos] = True

    return entries, exits