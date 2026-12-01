import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "theta": (1.0, 4.0, "float"),
}

_WINDOW = 120
_MITAD = 0.5


def _broker_hour(df):
    return df.index.hour


def _broker_day(df):
    hour = df.index.hour
    # jornada de broker: cambia de dia cuando hour == 0, pero esa barra no existe en xauusd;
    # igualmente usamos la fecha civil del indice como proxy de jornada de broker
    return df.index.normalize()


def indicators(df, theta):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    log_ret = np.log(close / close.shift(1))
    sigma_fija = log_ret.rolling(window=_WINDOW).std().shift(1)

    hour = pd.Series(_broker_hour(df), index=df.index)
    day = pd.Series(_broker_day(df), index=df.index)

    # ref: cierre de la ultima barra con hora de broker <= 23 de la jornada ANTERIOR
    # como la jornada de broker se identifica por la fecha civil, tomamos el ultimo
    # cierre disponible de cada dia y lo propagamos al dia siguiente
    last_close_of_day = close.groupby(day).transform("last")
    # desplazamos por dia: el ref del dia D es el last_close_of_day del dia D-1
    day_codes = day.factorize()[0]
    day_series = pd.Series(day_codes, index=df.index)
    unique_days = pd.Series(day.unique()).sort_values().reset_index(drop=True)
    last_close_map = {}
    for d in unique_days:
        mask = day == d
        last_close_map[d] = close[mask].iloc[-1]

    day_list = list(unique_days)
    prev_close_map = {}
    for i, d in enumerate(day_list):
        if i == 0:
            prev_close_map[d] = np.nan
        else:
            prev_close_map[d] = last_close_map[day_list[i - 1]]

    ref = day.map(prev_close_map)

    drop_frac = (ref - close) / close
    half_range_ok = close >= (low + _MITAD * (high - low))

    h = int(np.clip(round(8 * theta), 14, 26))

    out = pd.DataFrame(index=df.index)
    out["sigma_fija"] = sigma_fija
    out["ref"] = ref
    out["drop_frac"] = drop_frac
    out["half_range_ok"] = half_range_ok.astype(float)
    out["hour"] = hour.astype(float)
    out["theta_sigma"] = theta * sigma_fija
    out["h_barras"] = float(h)

    return out


def generate_signals(df, theta):
    close = df["close"]
    ind = indicators(df, theta)

    sigma_fija = ind["sigma_fija"]
    drop_frac = ind["drop_frac"]
    half_range_ok = ind["half_range_ok"] == 1.0
    hour = ind["hour"]
    h = int(ind["h_barras"].iloc[0]) if len(ind) > 0 else 14

    day = pd.Series(_broker_day(df), index=df.index)

    core_hours = (hour >= 3) & (hour <= 9)
    cond_drop = drop_frac >= (theta * sigma_fija)
    valid = sigma_fija.notna() & drop_frac.notna()

    raw_signal = core_hours & cond_drop & half_range_ok & valid

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    entry_target = np.nan
    entered_day = None

    day_values = day.values
    close_values = close.values
    raw_signal_values = raw_signal.values

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            hit_target = close_values[i] >= entry_target
            hit_time = bars_held >= h
            if hit_target or hit_time:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                entry_target = np.nan
            continue

        if not raw_signal_values[i]:
            continue

        current_day = day_values[i]
        if entered_day is not None and current_day == entered_day:
            continue

        entries.iloc[i] = True
        in_position = True
        entry_idx = i
        entry_price = close_values[i]
        entry_target = entry_price * (1.0 + theta * sigma_fija.iloc[i])
        entered_day = current_day

    return entries, exits