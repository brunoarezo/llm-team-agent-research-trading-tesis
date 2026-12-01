import pandas as pd
import numpy as np

PARAM_SPACE = {
    "pos_umbral": (0.15, 0.60, "float"),
    "rango_mult": (0.5, 1.8, "float"),
    "rango_lookback": (4, 40, "int"),
    "hold_bars": (1, 6, "int"),
}


def _week_id(df):
    # Lunes de la semana calendario de cada barra (dato puramente de calendario,
    # no depende del precio ni del futuro).
    return (df.index - pd.to_timedelta(df.index.dayofweek, unit="D")).normalize()


def indicators(df, pos_umbral, rango_mult, rango_lookback, hold_bars):
    week_id = _week_id(df)
    grp = df.groupby(week_id)

    # Rango de la semana EN CURSO usando solo barras ya cerradas hasta la actual
    # (expanding max/min dentro de la semana: causal, sin mirar el futuro).
    cummax_high = grp["high"].cummax()
    cummin_low = grp["low"].cummin()
    week_range_sofar = cummax_high - cummin_low

    pos = (df["close"] - cummin_low) / week_range_sofar.replace(0, np.nan)

    # Rango COMPLETO de cada semana (se usa únicamente para semanas ya
    # terminadas, vía shift(1) a nivel semanal antes de mapear a las barras).
    weekly = df.copy()
    weekly["week_id"] = week_id
    weekly_agg = weekly.groupby("week_id").agg(
        week_high=("high", "max"), week_low=("low", "min")
    )
    weekly_agg["week_range_full"] = weekly_agg["week_high"] - weekly_agg["week_low"]

    # shift(1) a nivel semanal: para la semana W solo usa semanas W-1, W-2, ...
    # que ya están 100% cerradas en cualquier barra de la semana W.
    hist_range_shifted = weekly_agg["week_range_full"].shift(1)
    median_hist_range_weekly = hist_range_shifted.rolling(
        rango_lookback, min_periods=rango_lookback
    ).median()

    median_hist_range = week_id.map(median_hist_range_weekly)

    # Número de barra dentro de la semana (causal: cuenta desde el inicio).
    bar_number_in_week = grp.cumcount() + 1

    out = pd.DataFrame(
        {
            "pos": pos,
            "week_range_sofar": week_range_sofar,
            "median_hist_range": median_hist_range,
            "bar_number_in_week": bar_number_in_week,
        },
        index=df.index,
    )
    return out


def generate_signals(df, pos_umbral, rango_mult, rango_lookback, hold_bars):
    ind = indicators(df, pos_umbral, rango_mult, rango_lookback, hold_bars)
    week_id = _week_id(df)
    grp = df.groupby(week_id)

    # Última barra de la semana: no depende de hora fija, se detecta por
    # estructura de agrupamiento (técnica de calendario, no de precio futuro).
    is_last_bar_of_week = grp.cumcount(ascending=False) == 0
    is_friday = df.index.dayofweek == 4

    cond_pos = ind["pos"] < pos_umbral
    cond_rango = ind["week_range_sofar"] < (rango_mult * ind["median_hist_range"])
    cond_valid = ind["median_hist_range"].notna() & ind["week_range_sofar"].notna()

    entries = is_last_bar_of_week & is_friday & cond_pos & cond_rango & cond_valid
    entries = entries.fillna(False)

    # Número de semana en orden cronológico (factorize respeta el orden de
    # aparición de los datos, ya ordenados por tiempo ascendente: no usa
    # información futura, solo etiqueta semanas ya vistas).
    week_num = pd.Series(pd.factorize(week_id)[0], index=df.index)

    # Semanas en las que hubo entrada (a lo sumo una por semana, en el último
    # viernes de esa semana).
    entry_week_nums = set(week_num[entries].unique().tolist())

    bar_number_in_week = ind["bar_number_in_week"]

    # Salida: barra número hold_bars de la semana siguiente a una semana con
    # entrada. Se chequea contra la semana ANTERIOR (ya conocida), por lo que
    # es completamente causal.
    prev_week_had_entry = week_num.map(lambda w: (w - 1) in entry_week_nums)

    exits = prev_week_had_entry & (bar_number_in_week == hold_bars)
    exits = exits.fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits