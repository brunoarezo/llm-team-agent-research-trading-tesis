import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_barras_antes": (0, 4, "int"),
    "umbral_viernes": (0.0, 1.0, "float"),
    "max_rango_sem": (0.01, 0.08, "float"),
    "lookback_sem": (4, 40, "int"),
    "hold_bars": (1, 5, "int"),
}


def _build_day_frame(df):
    """Agrega estadisticas por dia calendario a partir de las barras intradiarias."""
    date = pd.Series(df.index.normalize(), index=df.index)

    day_high = df["high"].groupby(date).max()
    day_low = df["low"].groupby(date).min()
    day_close = df["close"].groupby(date).last()
    day_count = df["close"].groupby(date).size()

    day_frame = pd.DataFrame(
        {"high": day_high, "low": day_low, "close": day_close, "count": day_count}
    ).sort_index()
    day_frame["dow"] = day_frame.index.dayofweek
    day_frame["week_start"] = day_frame.index - pd.to_timedelta(day_frame["dow"], unit="D")
    day_frame["day_pos_in_week"] = day_frame.groupby("week_start").cumcount()
    return date, day_frame


def _compute_core(df, n_barras_antes, umbral_viernes, max_rango_sem, lookback_sem, hold_bars):
    date, day_frame = _build_day_frame(df)

    # posicion de la barra dentro de su propio dia (causal: conteo corriente desde el inicio del dia)
    bar_num_in_day = date.groupby(date).cumcount()

    # posicion del dia dentro de su semana (0 = primera sesion disponible: lunes, o primer dia habil)
    day_pos_in_week_map = day_frame["day_pos_in_week"]
    day_pos_in_week = date.map(day_pos_in_week_map)

    # --- rango semanal (lunes a jueves ya cerrados) y cierre del jueves, indexado por semana ---
    mon_thu = day_frame[day_frame["dow"] <= 3]
    week_high = mon_thu.groupby("week_start")["high"].max()
    week_low = mon_thu.groupby("week_start")["low"].min()
    thu_close = mon_thu[mon_thu["dow"] == 3].groupby("week_start")["close"].last()
    weekly_range_pct_by_week = (week_high - week_low) / thu_close

    bar_week_start = date - pd.to_timedelta(date.dt.dayofweek, unit="D")
    weekly_range_pct_full = bar_week_start.map(weekly_range_pct_by_week)
    thu_close_full = bar_week_start.map(thu_close)

    is_friday = date.dt.dayofweek == 4

    # Solo tiene sentido (y es causal) usar el rango semanal / cierre del jueves en las barras
    # del viernes, ya que ahi lunes-jueves estan completamente cerrados. En cualquier otro dia
    # de la semana esos datos referirian al futuro de esa misma semana, por eso se anulan.
    weekly_range_pct = weekly_range_pct_full.where(is_friday)
    thu_close_for_bar = thu_close_full.where(is_friday)

    # --- retorno acumulado desde el cierre del jueves hasta la barra anterior a la actual ---
    prev_close = df["close"].shift(1)
    ret_since_thu_full = prev_close / thu_close_for_bar - 1.0
    ret_since_thu = ret_since_thu_full.where(is_friday)

    # --- longitud esperada de la sesion del viernes, estimada SOLO con viernes previos ---
    fridays = day_frame[day_frame["dow"] == 4].copy()
    fridays["expected_count"] = (
        fridays["count"].shift(1).rolling(window=lookback_sem, min_periods=1).mean()
    )
    fridays["target_bar_num"] = (fridays["expected_count"] - 1 - n_barras_antes).round()
    target_bar_num_full = date.map(fridays["target_bar_num"])
    target_bar_num = target_bar_num_full.where(is_friday)

    # --- volumen de la barra actual vs promedio de barras equivalentes de viernes previos ---
    friday_mask = is_friday.values
    fb = pd.DataFrame(
        {
            "volume": df["volume"].values,
            "bar_num_in_day": bar_num_in_day.values,
        },
        index=df.index,
    )[friday_mask]

    vol_avg_equiv_fb = fb.groupby("bar_num_in_day")["volume"].transform(
        lambda s: s.shift(1).rolling(window=lookback_sem, min_periods=1).mean()
    )
    vol_avg_equiv = pd.Series(np.nan, index=df.index)
    vol_avg_equiv.loc[fb.index] = vol_avg_equiv_fb.values

    volume_ratio_full = df["volume"] / vol_avg_equiv
    volume_ratio = volume_ratio_full.where(is_friday)

    out = pd.DataFrame(
        {
            "bar_num_in_day": bar_num_in_day.astype(float),
            "day_pos_in_week": day_pos_in_week.astype(float),
            "weekly_range_pct": weekly_range_pct,
            "ret_since_thu": ret_since_thu,
            "target_bar_num": target_bar_num,
            "vol_avg_equiv": vol_avg_equiv,
            "volume_ratio": volume_ratio,
        },
        index=df.index,
    )
    return out, is_friday, day_pos_in_week


def indicators(df, n_barras_antes, umbral_viernes, max_rango_sem, lookback_sem, hold_bars):
    out, _, _ = _compute_core(
        df, n_barras_antes, umbral_viernes, max_rango_sem, lookback_sem, hold_bars
    )
    return out


def generate_signals(df, n_barras_antes, umbral_viernes, max_rango_sem, lookback_sem, hold_bars):
    out, is_friday, day_pos_in_week = _compute_core(
        df, n_barras_antes, umbral_viernes, max_rango_sem, lookback_sem, hold_bars
    )

    cond_bar = out["bar_num_in_day"] == out["target_bar_num"]
    cond1 = out["ret_since_thu"] < (-umbral_viernes / 100.0)
    cond2 = out["weekly_range_pct"] < max_rango_sem
    cond3 = out["volume_ratio"] > 1.0

    entries = is_friday & cond_bar & cond1 & cond2 & cond3
    entries = entries.fillna(False).astype(bool)

    exits = (day_pos_in_week == 0) & (out["bar_num_in_day"] == (hold_bars - 1))
    exits = exits.fillna(False).astype(bool)

    return entries, exits