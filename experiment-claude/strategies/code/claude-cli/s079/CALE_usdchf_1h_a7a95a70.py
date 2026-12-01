import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_dow": (1, 3, "int"),      # 0=lunes ... día objetivo de entrada (martes por defecto=1)
    "exit_dow": (2, 4, "int"),       # día objetivo de salida (miércoles por defecto=2)
    "entry_hour": (0, 23, "int"),    # hora de entrada dentro del día objetivo
    "exit_hour": (0, 23, "int"),     # hora de salida dentro del día objetivo
    "monday_dow": (0, 1, "int"),     # día que representa "lunes" (inicio de semana), fijo por defecto
}


def _monday_stats(df, monday_dow):
    """Para cada barra, calcula la apertura, cierre y mínimo del día 'lunes'
    de la semana ISO correspondiente, usando solo datos ya cerrados
    (el día lunes completo, materializado antes de ser consultado por
    barras de días posteriores)."""
    dow = df.index.dayofweek
    date = df.index.date
    iso_year = df.index.isocalendar().year.values
    iso_week = df.index.isocalendar().week.values
    week_key = pd.Series(list(zip(iso_year, iso_week)), index=df.index)

    is_monday = dow == monday_dow

    # Apertura, cierre y mínimo por día (agregados diarios)
    daily = pd.DataFrame({
        "date": date,
        "week_key": week_key.values,
        "is_monday": is_monday,
        "open": df["open"].values,
        "close": df["close"].values,
        "low": df["low"].values,
    })

    # Para cada día calendario, primer open, último close, mínimo low
    day_group = daily.groupby("date", sort=True)
    day_open = day_group["open"].transform("first")
    day_close = day_group["close"].transform("last")
    day_low = day_group["low"].transform("min")
    day_is_monday = day_group["is_monday"].transform("first")
    day_week_key = day_group["week_key"].transform("first")

    day_summary = pd.DataFrame({
        "date": daily["date"].values,
        "week_key": day_week_key.values,
        "is_monday": day_is_monday.values,
        "day_open": day_open.values,
        "day_close": day_close.values,
        "day_low": day_low.values,
    }).drop_duplicates(subset="date").reset_index(drop=True)

    monday_rows = day_summary[day_summary["is_monday"]].copy()
    monday_rows = monday_rows.rename(columns={
        "day_open": "monday_open",
        "day_close": "monday_close",
        "day_low": "monday_low",
    })[["week_key", "monday_open", "monday_close", "monday_low", "date"]]
    monday_rows = monday_rows.rename(columns={"date": "monday_date"})

    # Unir por semana ISO
    daily2 = daily[["date", "week_key"]].drop_duplicates(subset="date")
    merged = daily2.merge(monday_rows, on="week_key", how="left")
    merged = merged.set_index("date")

    # Mapear cada barra a los valores del lunes de su semana
    bar_dates = pd.Series(date, index=df.index)
    monday_open_s = bar_dates.map(merged["monday_open"])
    monday_close_s = bar_dates.map(merged["monday_close"])
    monday_low_s = bar_dates.map(merged["monday_low"])
    monday_date_s = bar_dates.map(merged["monday_date"])

    monday_open_s.index = df.index
    monday_close_s.index = df.index
    monday_low_s.index = df.index
    monday_date_s.index = df.index

    # Solo disponible (no NaN) cuando la barra actual es estrictamente
    # posterior al día calendario del lunes (día previo cerrado).
    bar_date_arr = pd.Series(date, index=df.index)
    available = bar_date_arr > monday_date_s

    monday_open_s = monday_open_s.where(available)
    monday_close_s = monday_close_s.where(available)
    monday_low_s = monday_low_s.where(available)

    return monday_open_s, monday_close_s, monday_low_s


def indicators(df, entry_dow, exit_dow, entry_hour, exit_hour, monday_dow):
    monday_open, monday_close, monday_low = _monday_stats(df, monday_dow)

    monday_bullish_franc = (monday_close < monday_open).astype(float)  # franco fortalecido = 1.0

    dow = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["monday_open"] = monday_open
    out["monday_close"] = monday_close
    out["monday_low"] = monday_low
    out["monday_bullish_franc"] = monday_bullish_franc
    out["dow"] = dow.astype(float)
    out["hour"] = hour.astype(float)
    out["is_entry_bar"] = ((dow == entry_dow) & (hour == entry_hour)).astype(float)
    out["is_exit_bar"] = ((dow == exit_dow) & (hour == exit_hour)).astype(float)
    return out


def generate_signals(df, entry_dow, exit_dow, entry_hour, exit_hour, monday_dow):
    ind = indicators(df, entry_dow, exit_dow, entry_hour, exit_hour, monday_dow)

    monday_close = ind["monday_close"]
    monday_open = ind["monday_open"]
    monday_low = ind["monday_low"]

    valid_monday_data = monday_close.notna() & monday_open.notna()
    franc_strengthened = (monday_close < monday_open) & valid_monday_data

    entries = (ind["is_entry_bar"] == 1.0) & franc_strengthened

    # Salida programada por hora/día objetivo
    scheduled_exit = (ind["is_exit_bar"] == 1.0)

    # Salida por stop estructural: precio cae por debajo del mínimo del lunes
    structural_stop = (df["close"] < monday_low) & monday_low.notna()

    exits = scheduled_exit | structural_stop

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits