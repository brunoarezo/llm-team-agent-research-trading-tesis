import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (10, 16, "int"),
    "umbral_retorno": (0.1, 2.0, "float"),
    "hold_bars": (1, 8, "int"),
    "stop_low_mult": (0.5, 2.0, "float"),
}


def _is_monday(idx):
    return idx.weekday == 0


def _is_friday(idx):
    return idx.weekday == 4


def indicators(df, hora_entrada, umbral_retorno, hold_bars, stop_low_mult):
    idx = df.index

    dates = pd.Series(idx.date, index=idx)
    hours = pd.Series(idx.hour, index=idx)
    weekdays = pd.Series(idx.weekday, index=idx)

    # Retorno acumulado del viernes: open de la primera barra del viernes
    # vs close de la última barra del viernes, calculado solo con barras ya
    # cerradas (sin shift negativo, sin mirar al futuro).
    friday_mask = weekdays == 4

    friday_open = df["open"].where(friday_mask).groupby(dates).transform("first")
    friday_close = df["close"].where(friday_mask).groupby(dates).transform("last")
    friday_ret_per_day = (friday_close - friday_open) / friday_open

    # Para cada día, el retorno del viernes de esa semana (si lo hubo).
    # Se asocia por fecha de calendario del propio viernes; como un viernes
    # solo puede conocerse una vez terminado, propagamos el valor calculado
    # con datos de ESE mismo viernes (ya cerrado) hacia delante usando el
    # último valor disponible hasta la barra actual (sin mirar al futuro).
    friday_ret_by_day = friday_ret_per_day.groupby(dates).transform("first")
    # valor diario (un escalar por fecha), tomamos el último conocido hasta la fecha actual
    daily_last = friday_ret_by_day.groupby(dates).last()
    daily_last_ffill = daily_last.ffill()
    friday_return = dates.map(daily_last_ffill)
    friday_return = pd.Series(friday_return.values, index=idx)

    # Retorno acumulado desde apertura americana hasta la barra actual, por día
    day_open = df["open"].groupby(dates).transform("first")
    intraday_return = (df["close"] - day_open) / day_open

    out = pd.DataFrame(index=idx)
    out["is_monday"] = _is_monday(idx)
    out["hour"] = hours.values
    out["prev_friday_return"] = friday_return.values
    out["intraday_return"] = intraday_return.values
    out["day_low"] = df["low"].values
    return out


def generate_signals(df, hora_entrada, umbral_retorno, hold_bars, stop_low_mult):
    ind = indicators(df, hora_entrada, umbral_retorno, hold_bars, stop_low_mult)

    entries = (
        ind["is_monday"]
        & (ind["hour"] == hora_entrada)
        & (ind["prev_friday_return"] > (umbral_retorno / 100.0))
    )
    entries = entries.fillna(False).astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    entry_low = df["low"].values
    low_vals = df["low"].values

    entry_positions = np.where(entries.values)[0]
    for pos in entry_positions:
        stop_level = entry_low[pos] * stop_low_mult
        target_pos = min(pos + hold_bars, n - 1)
        exit_pos = target_pos
        for j in range(pos + 1, min(pos + hold_bars + 1, n)):
            if low_vals[j] < stop_level:
                exit_pos = j
                break
        exits.iloc[exit_pos] = True

    return entries, exits