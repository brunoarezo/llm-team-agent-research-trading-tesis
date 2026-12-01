import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "or_bars": (2, 6, "int"),
    "buffer": (0.0005, 0.006, "float"),
    "range_mult": (0.6, 1.6, "float"),
    "stop_atr": (1.0, 4.0, "float"),
    "session_bars": (10, 20, "int"),
}


def _session_id(df):
    # Cada día de negociación es una sesión distinta.
    return df.index.normalize()


def indicators(df, or_bars, buffer, range_mult, stop_atr, session_bars):
    session = _session_id(df)

    bar_range = df["high"] - df["low"]
    avg_range_20 = bar_range.rolling(20, min_periods=20).mean()

    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - df["close"].shift(1)).abs()
    tr3 = (df["low"] - df["close"].shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr14 = tr.rolling(14, min_periods=14).mean()

    bar_in_session = pd.Series(np.arange(len(df)), index=df.index).groupby(session).cumcount()

    # Máximo del rango de apertura: solo con las barras 0..or_bars-1 de la sesión.
    or_mask = bar_in_session < or_bars
    high_or_only = df["high"].where(or_mask)
    # cummax dentro de cada sesión, usando solo las barras de apertura ya cerradas
    or_high_running = high_or_only.groupby(session).cummax()
    # Una vez formado el rango (bar_in_session >= or_bars - 1), el OR_high queda fijo:
    # se propaga hacia adelante el último valor calculado con las barras iniciales.
    or_high_fixed_at_end = or_high_running.where(bar_in_session == (or_bars - 1))
    or_high = or_high_fixed_at_end.groupby(session).ffill()

    or_formed = bar_in_session >= or_bars

    out = pd.DataFrame(index=df.index)
    out["bar_in_session"] = bar_in_session
    out["or_high"] = or_high
    out["or_formed"] = or_formed
    out["avg_range_20"] = avg_range_20
    out["bar_range"] = bar_range
    out["atr14"] = atr14
    out["breakout_level"] = or_high * (1 + buffer)
    out["session_bars"] = session_bars
    return out


def generate_signals(df, or_bars, buffer, range_mult, stop_atr, session_bars):
    ind = indicators(df, or_bars, buffer, range_mult, stop_atr, session_bars)
    session = _session_id(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    or_formed = ind["or_formed"]
    breakout_level = ind["breakout_level"]
    or_high = ind["or_high"]
    bar_range = ind["bar_range"]
    avg_range_20 = ind["avg_range_20"]
    bar_in_session = ind["bar_in_session"]

    breakout_condition = (
        or_formed
        & (df["close"] > breakout_level)
        & (bar_range > (avg_range_20 * range_mult))
        & or_high.notna()
        & avg_range_20.notna()
    )

    in_position = False
    entry_price = None
    stop_price = None
    current_session = None

    sessions = session.values
    closes = df["close"].values
    highs = df["high"].values
    lows = df["low"].values
    atr_vals = ind["atr14"].values
    or_high_vals = or_high.values
    breakout_vals = breakout_condition.values
    bis_vals = bar_in_session.values
    sess_bars_param = session_bars

    n = len(df)
    entered_this_session = False

    for i in range(n):
        sess = sessions[i]
        if sess != current_session:
            # nueva sesión: resetear estado
            current_session = sess
            entered_this_session = False
            if in_position:
                # forzar cierre al final de la sesión anterior (barra i-1 ya emitida)
                in_position = False
                entry_price = None
                stop_price = None

        if in_position:
            # comprobar salidas
            close_below_or = closes[i] < or_high_vals[i] if not math.isnan(or_high_vals[i]) else False
            stop_hit = (stop_price is not None) and (lows[i] <= stop_price)
            is_last_bar_session = bis_vals[i] >= (sess_bars_param - 1)

            if close_below_or or stop_hit or is_last_bar_session:
                exits.iloc[i] = True
                in_position = False
                entry_price = None
                stop_price = None
            continue

        if (not entered_this_session) and breakout_vals[i]:
            entries.iloc[i] = True
            in_position = True
            entered_this_session = True
            entry_price = closes[i]
            atr_i = atr_vals[i]
            if not math.isnan(atr_i):
                stop_price = entry_price - stop_atr * atr_i
            else:
                stop_price = None

    return entries, exits