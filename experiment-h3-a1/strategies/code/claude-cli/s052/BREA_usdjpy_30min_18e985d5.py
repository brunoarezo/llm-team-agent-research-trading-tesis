import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "or_bars": (2, 8, "int"),
    "buffer_atr": (0.05, 1.0, "float"),
    "vol_mult": (0.8, 3.0, "float"),
    "hold_bars": (2, 20, "int"),
    "stop_atr": (0.5, 4.0, "float"),
}


def _session_id(index):
    # Sesión de Tokio: se identifica cada día natural (en la zona horaria del
    # índice) como una sesión distinta. Se asume que el df ya viene filtrado
    # o que la sesión de Tokio empieza con la apertura del día.
    return pd.Series(index.date, index=index)


def indicators(df, or_bars, buffer_atr, vol_mult, hold_bars, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14, min_periods=14).mean()

    session = _session_id(df.index)

    # Rango de apertura: máximo/mínimo de las primeras `or_bars` barras
    # cerradas de cada sesión. Se calcula con groupby + cummax/cummin
    # desplazado una barra para no incluir la barra en curso.
    grp = high.groupby(session)
    or_high_running = grp.cummax()
    grp_low = low.groupby(session)
    or_low_running = grp_low.cummin()

    # Contador de barra dentro de la sesión (0-indexado)
    bar_in_session = session.groupby(session).cumcount()

    # El rango de apertura queda fijado en el valor acumulado hasta la barra
    # `or_bars - 1` (0-indexada) de cada sesión; antes de eso no existe.
    or_high_at_boundary = or_high_running.where(bar_in_session == (or_bars - 1))
    or_low_at_boundary = or_low_running.where(bar_in_session == (or_bars - 1))

    or_high_fixed = or_high_at_boundary.groupby(session).transform(
        lambda s: s.ffill()
    )
    or_low_fixed = or_low_at_boundary.groupby(session).transform(
        lambda s: s.ffill()
    )

    # Solo válido desde que el rango está definido (bar_in_session >= or_bars)
    # y usando el valor de la barra ANTERIOR (ya cerrada), nunca la actual.
    or_high_valid = or_high_fixed.where(bar_in_session >= or_bars)
    or_low_valid = or_low_fixed.where(bar_in_session >= or_bars)

    or_high_prev = or_high_valid.shift(1)
    or_low_prev = or_low_valid.shift(1)

    vol_ma20 = volume.rolling(20, min_periods=20).mean().shift(1)
    vol_ma20_current = volume.rolling(20, min_periods=20).mean()

    breakout_level = or_high_prev + buffer_atr * atr14
    stop_level = close - stop_atr * atr14

    out = pd.DataFrame(index=df.index)
    out["atr14"] = atr14
    out["bar_in_session"] = bar_in_session
    out["or_high"] = or_high_prev
    out["or_low"] = or_low_prev
    out["breakout_level"] = breakout_level
    out["vol_ma20"] = vol_ma20_current
    out["stop_level"] = stop_level
    return out


def generate_signals(df, or_bars, buffer_atr, vol_mult, hold_bars, stop_atr):
    ind = indicators(df, or_bars, buffer_atr, vol_mult, hold_bars, stop_atr)

    close = df["close"]
    volume = df["volume"]
    session = _session_id(df.index)

    or_high = ind["or_high"]
    or_low = ind["or_low"]
    breakout_level = ind["breakout_level"]
    vol_ma20 = ind["vol_ma20"].shift(1)
    bar_in_session = ind["bar_in_session"]

    has_range = or_high.notna() & or_low.notna() & vol_ma20.notna()

    breakout_cond = (
        has_range
        & (bar_in_session >= or_bars)
        & (close > breakout_level)
        & (volume > vol_mult * vol_ma20)
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    low_vals = df["low"].values
    or_low_vals = or_low.values
    atr_vals = ind["atr14"].values
    breakout_vals = breakout_cond.values
    session_vals = session.values

    in_position = False
    entry_idx = -1
    entry_price = 0.0
    stop_price = 0.0
    session_traded = None  # sesión en la que ya se hizo la única entrada permitida

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            exit_now = False

            if bars_held >= hold_bars:
                exit_now = True

            if not math.isnan(or_low_vals[i]) and close_vals[i] < or_low_vals[i]:
                exit_now = True

            if low_vals[i] <= stop_price:
                exit_now = True

            if session_vals[i] != session_vals[entry_idx]:
                # cambio de sesión: cerramos si aún no se ha cerrado por otra razón
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
            continue

        cur_session = session_vals[i]
        if session_traded == cur_session:
            continue

        if breakout_vals[i] and not math.isnan(atr_vals[i]):
            entries.iloc[i] = True
            in_position = True
            entry_idx = i
            entry_price = close_vals[i]
            stop_price = entry_price - stop_atr * atr_vals[i]
            session_traded = cur_session

    return entries, exits