import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (0, 23, "int"),
    "hold_bars": (2, 40, "int"),
    "umbral_caida": (0.005, 0.05, "float"),
}


def _build_context(df, hora_entrada):
    """Construye, de forma estrictamente causal, las columnas de calendario
    necesarias: candidato de entrada (lunes u, si falta, martes, a
    hora_entrada) y el cierre del último viernes conocido y del viernes
    anterior a ese, disponibles solo a partir del sábado siguiente."""
    idx = df.index
    dow = idx.dayofweek          # lunes=0 ... domingo=6
    hour = idx.hour
    iso = idx.isocalendar()
    week_key = iso["year"].astype(np.int64) * 100 + iso["week"].astype(np.int64)
    week_key = pd.Series(week_key.values, index=idx)

    is_monday_hour = pd.Series((dow == 0) & (hour == hora_entrada), index=idx)
    is_tuesday_hour = pd.Series((dow == 1) & (hour == hora_entrada), index=idx)

    # Conteo acumulado (causal: solo usa la barra actual y anteriores dentro
    # de la misma semana, en orden cronológico) de barras "lunes a la hora
    # de entrada" vistas hasta el momento. Si al llegar al martes ese
    # contador sigue en 0, significa que el lunes no existió en los datos.
    monday_seen = is_monday_hour.astype(int).groupby(week_key).cumsum()
    monday_missing_so_far = monday_seen == 0

    entry_candidate = is_monday_hour | (is_tuesday_hour & monday_missing_so_far)

    # --- Cierre del viernes, disponible solo desde el sábado siguiente ---
    friday_mask = dow == 4
    friday_dates = idx.normalize()[friday_mask]
    friday_closes = df["close"].to_numpy()[friday_mask]

    if len(friday_dates) > 0:
        friday_daily_last = pd.Series(friday_closes, index=friday_dates)
        friday_daily_last = friday_daily_last.groupby(level=0).last().sort_index()
        # El valor de un viernes solo se declara "conocido" a partir del
        # sábado 00:00 de esa misma fecha (estrictamente posterior a
        # cualquier barra del propio viernes, incluida su última barra
        # horaria), evitando cualquier fuga intradía dentro del viernes.
        available_from = friday_daily_last.copy()
        available_from.index = available_from.index + pd.Timedelta(days=1)

        prev_available_from = available_from.shift(1)  # viernes anterior al anterior

        last_friday_close = available_from.reindex(idx, method="ffill")
        prev_friday_close = prev_available_from.reindex(idx, method="ffill")
    else:
        last_friday_close = pd.Series(np.nan, index=idx)
        prev_friday_close = pd.Series(np.nan, index=idx)

    last_friday_close = pd.Series(last_friday_close.to_numpy(), index=idx)
    prev_friday_close = pd.Series(prev_friday_close.to_numpy(), index=idx)

    ret_semana_previa = last_friday_close / prev_friday_close - 1.0

    return entry_candidate, last_friday_close, prev_friday_close, ret_semana_previa


def indicators(df, hora_entrada, hold_bars, umbral_caida):
    entry_candidate, last_friday_close, prev_friday_close, ret_semana_previa = _build_context(
        df, hora_entrada
    )

    condition_ok = ret_semana_previa > (-umbral_caida)
    condition_ok = condition_ok.fillna(False)

    out = pd.DataFrame(index=df.index)
    out["last_friday_close"] = last_friday_close
    out["prev_friday_close"] = prev_friday_close
    out["ret_semana_previa"] = ret_semana_previa
    out["entry_candidate"] = entry_candidate.astype(float)
    out["condition_ok"] = condition_ok.astype(float)
    out["hold_bars_param"] = float(hold_bars)
    return out


def generate_signals(df, hora_entrada, hold_bars, umbral_caida):
    ind = indicators(df, hora_entrada, hold_bars, umbral_caida)

    entry_candidate = ind["entry_candidate"].astype(bool)
    ret_ok = ind["ret_semana_previa"] > (-umbral_caida)
    has_data = ind["last_friday_close"].notna() & ind["prev_friday_close"].notna()

    entries = entry_candidate & ret_ok & has_data
    entries = entries.fillna(False)

    exits = entries.shift(hold_bars, fill_value=False)
    exits = exits.astype(bool)

    entries = entries.astype(bool)

    return entries, exits