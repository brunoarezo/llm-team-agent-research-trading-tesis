import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_len": (10, 24, "int"),
    "buffer_atr": (0.0, 0.5, "float"),
    "stop_atr": (0.75, 2.0, "float"),
}


def _session_date(index):
    return index.normalize()


def _atr(df, atr_len):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()
    return atr


def indicators(df, atr_len, buffer_atr, stop_atr):
    dates = _session_date(df.index)
    atr = _atr(df, atr_len)

    day_high = df["high"].groupby(dates).cummax()
    day_low = df["low"].groupby(dates).cummin()

    # máximo y mínimo de la sesión anterior completa (shift por día)
    daily_high = df.groupby(dates)["high"].max()
    daily_low = df.groupby(dates)["low"].min()
    prior_day_high = daily_high.shift(1).reindex(dates).to_numpy()
    prior_day_high = pd.Series(prior_day_high, index=df.index)
    prior_day_low = daily_low.shift(1).reindex(dates).to_numpy()
    prior_day_low = pd.Series(prior_day_low, index=df.index)

    breakout_level = prior_day_high + buffer_atr * atr

    # marca de última barra de la sesión (último timestamp de cada día)
    is_last_bar = dates != dates.to_series(index=df.index).shift(-1).reset_index(drop=True).set_axis(df.index)
    # recompute robustly below in generate_signals too; here just expose continuous values
    bar_count_in_day = df.groupby(dates).cumcount() if hasattr(df.groupby(dates), "cumcount") else None

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["prior_day_high"] = prior_day_high
    out["prior_day_low"] = prior_day_low
    out["breakout_level"] = breakout_level
    out["day_high_so_far"] = day_high
    out["day_low_so_far"] = day_low
    out["close"] = df["close"]
    return out


def generate_signals(df, atr_len, buffer_atr, stop_atr):
    dates = _session_date(df.index)
    atr = _atr(df, atr_len)

    daily_high = df.groupby(dates)["high"].max()
    prior_day_high_by_day = daily_high.shift(1)
    prior_day_high = dates.map(prior_day_high_by_day)
    prior_day_high = pd.Series(prior_day_high.values, index=df.index)

    breakout_level = prior_day_high + buffer_atr * atr

    # última barra de cada sesión: la siguiente barra pertenece a otro día (o no hay siguiente)
    next_date = dates.to_series(index=df.index).shift(-1)
    is_last_bar_of_day = (next_date.values != dates.values) | next_date.isna().values
    is_last_bar_of_day = pd.Series(is_last_bar_of_day, index=df.index)

    valid = prior_day_high.notna() & atr.notna()

    raw_entry = valid & (~is_last_bar_of_day) & (df["close"] > breakout_level)

    # máximo una entrada por día: solo la primera barra válida de cada día dispara
    already_entered_today = raw_entry.groupby(dates).cumsum()
    entries = raw_entry & (already_entered_today == 1)

    entries = entries.fillna(False)

    # Salida: stop por ATR o cierre obligatorio en última barra del día.
    # No podemos usar precio de entrada futuro: se evalúa barra a barra con
    # el precio de entrada vigente determinado por la señal de entries previa
    # (sin mirar al futuro), usando ffill del precio de cierre en la barra de entrada.
    entry_price = df["close"].where(entries).ffill()
    in_position_candidate = entries.groupby(dates).cumsum() > 0

    stop_hit = in_position_candidate & (df["close"] < (entry_price - stop_atr * atr))
    forced_close = in_position_candidate & is_last_bar_of_day

    exits = (stop_hit | forced_close).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits