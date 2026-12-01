import pandas as pd
import numpy as np

PARAM_SPACE = {
    "eu_start_hour": (4.0, 9.0, "float"),
    "eu_end_hour": (10.0, 14.0, "float"),
    "us_open_hour": (12.5, 15.5, "float"),
    "us_close_hour": (18.0, 22.0, "float"),
    "hold_bars": (2, 12, "int"),
}


def _session_components(df, eu_start_hour, eu_end_hour, us_open_hour, us_close_hour):
    idx = df.index

    hour_frac = pd.Series(idx.hour, index=idx).astype(float) + \
        pd.Series(idx.minute, index=idx).astype(float) / 60.0
    day_key = pd.Series(idx.floor("D"), index=idx)

    eu_mask = (hour_frac >= eu_start_hour) & (hour_frac < eu_end_hour)
    us_mask = (hour_frac >= us_open_hour) & (hour_frac < us_close_hour)

    # "primera barra" de cada sesión = pertenece a la sesión y la barra
    # anterior (dentro del mismo dia) no pertenecia a ella. Solo mira atras.
    prev_eu = eu_mask.groupby(day_key).shift(1)
    prev_eu = prev_eu.fillna(False).astype(bool)
    is_first_eu = eu_mask & (~prev_eu)

    prev_us = us_mask.groupby(day_key).shift(1)
    prev_us = prev_us.fillna(False).astype(bool)
    is_first_us = us_mask & (~prev_us)

    # Apertura de la primera barra europea, mantenida constante (ffill mira
    # solo hacia atras dentro del mismo dia) hasta el cierre del dia.
    eu_first_open = df["open"].where(is_first_eu).groupby(day_key).ffill()

    # Cierre/maximo de la ULTIMA barra europea vista hasta el momento: como
    # ffill solo propaga hacia adelante valores ya observados, en la barra de
    # apertura americana esto es exactamente el cierre/maximo de la ultima
    # barra europea (ya cerrada), sin usar nada futuro.
    eu_last_close = df["close"].where(eu_mask).groupby(day_key).ffill()
    eu_last_high = df["high"].where(eu_mask).groupby(day_key).ffill()

    eu_session_return = eu_last_close / eu_first_open - 1.0

    us_open_open = df["open"].where(is_first_us).groupby(day_key).ffill()
    us_open_close = df["close"].where(is_first_us).groupby(day_key).ffill()
    us_open_low = df["low"].where(is_first_us).groupby(day_key).ffill()

    displacement = us_open_close - eu_last_high

    return {
        "day_key": day_key,
        "hour_frac": hour_frac,
        "is_first_us": is_first_us,
        "eu_session_return": eu_session_return,
        "eu_last_high": eu_last_high,
        "us_open_open": us_open_open,
        "us_open_close": us_open_close,
        "us_open_low": us_open_low,
        "displacement": displacement,
    }


def indicators(df, eu_start_hour, eu_end_hour, us_open_hour, us_close_hour, hold_bars):
    comp = _session_components(df, eu_start_hour, eu_end_hour, us_open_hour, us_close_hour)

    out = pd.DataFrame(index=df.index)
    out["eu_session_return"] = comp["eu_session_return"]
    out["eu_last_high"] = comp["eu_last_high"]
    out["us_open_open"] = comp["us_open_open"]
    out["us_open_close"] = comp["us_open_close"]
    out["us_open_low"] = comp["us_open_low"]
    out["displacement"] = comp["displacement"]
    return out


def generate_signals(df, eu_start_hour, eu_end_hour, us_open_hour, us_close_hour, hold_bars):
    comp = _session_components(df, eu_start_hour, eu_end_hour, us_open_hour, us_close_hour)

    day_key = comp["day_key"]
    hour_frac = comp["hour_frac"]
    is_first_us = comp["is_first_us"]
    eu_session_return = comp["eu_session_return"]
    eu_last_high = comp["eu_last_high"]
    us_open_low = comp["us_open_low"]

    cond_a = eu_session_return < 0.0
    cond_b = (df["close"] > df["open"]) & (df["close"] > eu_last_high)

    signal_bar = (is_first_us & cond_a & cond_b).fillna(False)

    # La barra de apertura americana ya esta cerrada cuando se evalua la
    # condicion; se entra en la apertura de la barra SIGUIENTE.
    entries = signal_bar.shift(1, fill_value=False).astype(bool)

    n = len(df)
    pos = pd.Series(np.arange(n, dtype=float), index=df.index)

    entry_pos = pos.where(entries)
    last_entry_pos = entry_pos.ffill()

    entry_day = day_key.where(entries)
    last_entry_day = entry_day.ffill()

    stop_low_at_entry = us_open_low.where(entries).ffill()

    bars_since_entry = pos - last_entry_pos
    in_position = last_entry_pos.notna() & (day_key == last_entry_day)

    hold_exit = in_position & (bars_since_entry >= hold_bars)
    stop_exit = in_position & (df["close"] < stop_low_at_entry)
    time_exit = in_position & (hour_frac >= us_close_hour)

    exits = (hold_exit | stop_exit | time_exit) & in_position
    exits = exits.fillna(False).astype(bool)

    entries = entries.reindex(df.index).fillna(False).astype(bool)
    exits = exits.reindex(df.index).fillna(False).astype(bool)

    return entries, exits