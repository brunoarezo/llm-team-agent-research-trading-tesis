import pandas as pd
import numpy as np

PARAM_SPACE = {
    "or_bars": (1, 6, "int"),
    "atr_period": (5, 30, "int"),
    "buffer_atr": (0.0, 1.5, "float"),
    "vol_mult": (0.5, 3.0, "float"),
    "trail_atr": (0.5, 5.0, "float"),
}


def _core(df, or_bars, atr_period, buffer_atr, vol_mult, trail_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    day = df.index.normalize()

    # Posición del bar dentro de la sesión (0 = apertura) y rango restante
    bar_num = pd.Series(range(len(df)), index=df.index)
    bar_num = bar_num.groupby(day).transform(lambda s: pd.Series(range(len(s)), index=s.index))
    rev_rank = bar_num.groupby(day).transform(lambda s: pd.Series(range(len(s) - 1, -1, -1), index=s.index))

    # ATR(atr_period) causal, estándar (no reinicia por sesión)
    prev_close = close.shift(1)
    tr = pd.concat(
        [(high - low), (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    atr = tr.rolling(atr_period).mean()

    # Media de volumen de las 20 barras previas (excluye la barra actual)
    vol_ma = volume.rolling(20).mean().shift(1)

    # Rango de apertura: máximo/mínimo causal de las primeras or_bars barras,
    # materializado en el cierre de la última barra de ese rango y propagado
    # hacia adelante dentro de la misma sesión (sin usar barras futuras).
    cum_high = high.groupby(day).cummax()
    cum_low = low.groupby(day).cummin()

    or_high_point = cum_high.where(bar_num == (or_bars - 1))
    or_low_point = cum_low.where(bar_num == (or_bars - 1))

    or_high = or_high_point.groupby(day).transform(lambda s: s.ffill())
    or_low = or_low_point.groupby(day).transform(lambda s: s.ffill())

    breakout_level = or_high + buffer_atr * atr

    # Máximo de cierre alcanzado desde que termina el rango de apertura,
    # calculado de forma causal (cummax + ffill dentro de la sesión).
    post_or_close = close.where(bar_num >= or_bars)
    running_max_close = post_or_close.groupby(day).transform(lambda s: s.cummax().ffill())

    after_or = bar_num >= or_bars
    not_last_hour = rev_rank > 1  # excluye las 2 últimas barras de 30min (última hora)
    is_last_bar = rev_rank == 0

    return {
        "day": day,
        "bar_num": bar_num,
        "atr": atr,
        "vol_ma": vol_ma,
        "or_high": or_high,
        "or_low": or_low,
        "breakout_level": breakout_level,
        "running_max_close": running_max_close,
        "after_or": after_or,
        "not_last_hour": not_last_hour,
        "is_last_bar": is_last_bar,
    }


def indicators(df, or_bars, atr_period, buffer_atr, vol_mult, trail_atr):
    c = _core(df, or_bars, atr_period, buffer_atr, vol_mult, trail_atr)
    out = pd.DataFrame(index=df.index)
    out["atr"] = c["atr"]
    out["vol_ma"] = c["vol_ma"]
    out["or_high"] = c["or_high"]
    out["or_low"] = c["or_low"]
    out["breakout_level"] = c["breakout_level"]
    out["running_max_close"] = c["running_max_close"]
    out["bar_num"] = c["bar_num"]
    return out


def generate_signals(df, or_bars, atr_period, buffer_atr, vol_mult, trail_atr):
    c = _core(df, or_bars, atr_period, buffer_atr, vol_mult, trail_atr)

    close = df["close"]
    volume = df["volume"]
    day = c["day"]

    breakout_cond = close > c["breakout_level"]
    volume_cond = volume > (vol_mult * c["vol_ma"])

    raw_entries = (
        c["after_or"]
        & c["not_last_hour"]
        & breakout_cond
        & volume_cond
    ).fillna(False)

    # Solo la primera entrada válida por sesión
    entry_order = raw_entries.groupby(day).cumsum()
    entries = (raw_entries & (entry_order == 1)).fillna(False)

    structural_stop = (c["after_or"] & (close < c["or_low"])).fillna(False)
    trail_stop = (
        c["after_or"]
        & ((c["running_max_close"] - close) > (trail_atr * c["atr"]))
    ).fillna(False)
    end_of_session = c["is_last_bar"].fillna(False)

    exits = (structural_stop | trail_stop | end_of_session).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits