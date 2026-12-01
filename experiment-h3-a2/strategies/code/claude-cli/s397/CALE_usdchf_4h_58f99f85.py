import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada": (0, 4, "int"),
    "dias_previos": (2, 5, "int"),
    "hold_bars": (2, 10, "int"),
    "stop_rel": (0.002, 0.015, "float"),
}


def indicators(df, dia_entrada, dias_previos, hold_bars, stop_rel):
    close = df["close"]

    # Retorno de los dias_previos días hábiles anteriores, medido con barras
    # ya cerradas (sin usar la barra actual). Aproximamos "días hábiles" con
    # barras de 4h: 6 barras ~ 1 día de 24h, pero usamos el shift(1) para
    # asegurarnos de que el retorno está materializado antes de la barra actual.
    bars_per_day = 6
    lookback_bars = dias_previos * bars_per_day

    prev_close = close.shift(1)
    ref_close = close.shift(1 + lookback_bars)
    prev_return = (prev_close - ref_close) / ref_close

    dow = df.index.dayofweek
    dow_series = pd.Series(dow, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["prev_return"] = prev_return
    out["day_of_week"] = dow_series
    out["is_target_day"] = (dow_series == dia_entrada).astype(float)
    out["appreciation_signal"] = (prev_return < 0).astype(float)

    return out


def generate_signals(df, dia_entrada, dias_previos, hold_bars, stop_rel):
    close = df["close"]
    ind = indicators(df, dia_entrada, dias_previos, hold_bars, stop_rel)

    dow = ind["day_of_week"]
    prev_return = ind["prev_return"]

    # Sesión europea aproximada en barras 4h UTC: horas 7-13 cubren Londres/
    # Europa continental. Se usa la hora de la barra ya cerrada (df.index).
    hour = df.index.hour
    is_european_session = pd.Series(
        (hour >= 7) & (hour <= 13), index=df.index
    )

    is_target_day = (dow == dia_entrada)
    had_prior_appreciation = prev_return < 0

    raw_entry = is_target_day & is_european_session & had_prior_appreciation
    raw_entry = raw_entry.fillna(False)

    # Solo la primera barra cerrada del día objetivo que cumple la condición
    # (evita múltiples entradas el mismo día objetivo).
    date_only = pd.Series(df.index.date, index=df.index)
    is_new_day = date_only != date_only.shift(1)
    day_start_group = is_new_day.cumsum()

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    n = len(df)
    close_vals = close.values
    entry_taken_today = {}

    i = 0
    while i < n:
        if raw_entry.iloc[i]:
            grp = day_start_group.iloc[i]
            if grp not in entry_taken_today:
                entry_taken_today[grp] = True
                entries.iloc[i] = True

                entry_price = close_vals[i]
                stop_price = entry_price * (1.0 - stop_rel)

                exit_idx = None
                limit = min(i + hold_bars, n - 1)
                for j in range(i + 1, limit + 1):
                    if close_vals[j] <= stop_price:
                        exit_idx = j
                        break
                if exit_idx is None:
                    exit_idx = limit if limit > i else None

                if exit_idx is not None and exit_idx < n:
                    exits.iloc[exit_idx] = True
        i += 1

    return entries, exits