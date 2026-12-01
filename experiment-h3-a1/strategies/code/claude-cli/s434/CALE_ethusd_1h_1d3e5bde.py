import numpy as np
import pandas as pd

PARAM_SPACE = {
    "entry_hour": (10, 23, "int"),
    "vol_pct": (20.0, 90.0, "float"),
    "wk_ret_thr": (-0.05, 0.02, "float"),
    "hold_bars": (4, 48, "int"),
    "stop_pct": (0.01, 0.15, "float"),
}


def indicators(df, entry_hour, vol_pct, wk_ret_thr, hold_bars, stop_pct):
    idx = df.index
    dow = pd.Series(idx.dayofweek, index=idx)      # Lunes=0 ... Domingo=6
    hour = pd.Series(idx.hour, index=idx)

    iso = idx.isocalendar()
    yearweek = pd.Series(
        iso["year"].to_numpy() * 100 + iso["week"].to_numpy(), index=idx
    )

    # Volumen acumulado del fin de semana (sabado 00:00 en adelante) dentro de
    # la semana ISO en curso. Solo contribuye volumen de sabado/domingo.
    weekend_mask = dow >= 5
    vol_weekend = df["volume"].where(weekend_mask, 0.0)
    cum_weekend_vol = vol_weekend.groupby(yearweek).cumsum()

    # Total de volumen de fin de semana por semana ISO (se usa solo para
    # semanas ya cerradas, nunca para la semana en curso).
    weekly_totals = vol_weekend.groupby(yearweek).sum()
    unique_weeks = np.sort(weekly_totals.index.unique())
    totals_map = weekly_totals.to_dict()

    week_to_threshold = {}
    for i, wk in enumerate(unique_weeks):
        past_weeks = unique_weeks[max(0, i - 12): i]  # hasta 12 semanas previas, excluyendo la actual
        if len(past_weeks) == 0:
            week_to_threshold[wk] = np.nan
        else:
            past_vals = np.array([totals_map[w] for w in past_weeks], dtype=float)
            week_to_threshold[wk] = np.percentile(past_vals, vol_pct)

    vol_threshold = yearweek.map(week_to_threshold)

    # Cierre del viernes propagado hacia adelante de forma causal (ffill, no bfill).
    friday_close = df["close"].where(dow == 4).ffill()
    weekend_ret = (df["close"] - friday_close) / friday_close

    out = pd.DataFrame(
        {
            "cum_weekend_vol": cum_weekend_vol,
            "vol_threshold": vol_threshold,
            "weekend_ret": weekend_ret,
        },
        index=idx,
    )
    # hold_bars y stop_pct no alteran estos indicadores continuos; se usan
    # en generate_signals para construir la salida.
    _ = (hold_bars, stop_pct)
    return out


def generate_signals(df, entry_hour, vol_pct, wk_ret_thr, hold_bars, stop_pct):
    idx = df.index
    dow = pd.Series(idx.dayofweek, index=idx)
    hour = pd.Series(idx.hour, index=idx)

    ind = indicators(df, entry_hour, vol_pct, wk_ret_thr, hold_bars, stop_pct)

    cond_time = (dow == 6) & (hour == entry_hour)
    cond_vol = ind["cum_weekend_vol"] < ind["vol_threshold"]
    cond_ret = ind["weekend_ret"] < wk_ret_thr

    entries = (cond_time & cond_vol & cond_ret).fillna(False)
    entries = entries.astype(bool)

    # Salida por tiempo: hold_bars barras despues de cada entrada (causal).
    entry_id = entries.cumsum()
    bars_since_entry = entries.groupby(entry_id).cumcount()
    has_had_entry = entry_id > 0
    time_exit = (bars_since_entry >= hold_bars) & has_had_entry

    # Salida por stop: recorrido adverso desde el precio de la ultima entrada,
    # propagado de forma causal con ffill.
    entry_price = df["close"].where(entries).ffill()
    adverse_move = (df["close"] - entry_price) / entry_price
    stop_exit = (adverse_move <= -stop_pct) & has_had_entry
    stop_exit = stop_exit.fillna(False)

    exits = (time_exit | stop_exit).fillna(False).astype(bool)

    return entries, exits