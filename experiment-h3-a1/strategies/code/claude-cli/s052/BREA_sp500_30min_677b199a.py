import pandas as pd
import numpy as np

PARAM_SPACE = {
    "or_bars": (1, 4, "int"),
    "brk_atr": (0.1, 1.5, "float"),
    "vol_mult": (1.0, 3.0, "float"),
    "hold_max": (3, 13, "int"),
    "atr_period": (7, 21, "int"),
}


def _session_id(index):
    ts = pd.Series(index, index=index)
    session_date = ts.index.normalize()
    is_us_session = (ts.index.hour >= 14) | ((ts.index.hour == 13) & (ts.index.minute >= 30))
    # sesión US corre desde 14:30 UTC hasta el cierre; cualquier hora antes de 14:30 pertenece
    # a la sesión "anterior" en construcción, se descarta luego con la máscara us_session
    sid = session_date.where(is_us_session, other=pd.NaT)
    return sid


def indicators(df, or_bars, brk_atr, vol_mult, hold_max, atr_period):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    hour = df.index.hour
    minute = df.index.minute
    us_session = (hour > 14) | ((hour == 14) & (minute >= 30))
    us_session = pd.Series(us_session, index=df.index)

    session_date = pd.Series(df.index.normalize(), index=df.index)
    session_id = session_date.where(us_session)
    session_id = session_id.ffill()
    session_id = session_id.where(us_session)

    bar_num = us_session.groupby(session_id).cumcount()
    bar_num = pd.Series(bar_num.values, index=df.index)
    bar_num = bar_num.where(us_session)

    in_or = us_session & (bar_num < or_bars)

    or_high_raw = high.where(in_or)
    or_low_raw = low.where(in_or)

    or_high = or_high_raw.groupby(session_id).cummax()
    or_low = or_low_raw.groupby(session_id).cummin()
    or_high = pd.Series(or_high.values, index=df.index).groupby(session_id).ffill()
    or_low = pd.Series(or_low.values, index=df.index).groupby(session_id).ffill()
    or_high = pd.Series(or_high.values, index=df.index)
    or_low = pd.Series(or_low.values, index=df.index)

    # ATR(atr_period) sobre barras de 30min, usando solo datos pasados
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()

    vol_avg = volume.rolling(20, min_periods=20).mean().shift(1)

    breakout_level = or_high + brk_atr * atr

    post_or = us_session & (bar_num >= or_bars)

    out = pd.DataFrame(index=df.index)
    out["or_high"] = or_high
    out["or_low"] = or_low
    out["atr"] = atr
    out["vol_avg"] = vol_avg
    out["breakout_level"] = breakout_level
    out["us_session"] = us_session.astype(float)
    out["post_or"] = post_or.astype(float)
    out["bar_num"] = bar_num
    out["session_id_code"] = pd.factorize(session_id)[0].astype(float)
    return out


def generate_signals(df, or_bars, brk_atr, vol_mult, hold_max, atr_period):
    ind = indicators(df, or_bars, brk_atr, vol_mult, hold_max, atr_period)

    close = df["close"]
    volume = df["volume"]

    us_session = ind["us_session"].astype(bool)
    post_or = ind["post_or"].astype(bool)
    or_high = ind["or_high"]
    or_low = ind["or_low"]
    breakout_level = ind["breakout_level"]
    vol_avg = ind["vol_avg"]
    session_code = ind["session_id_code"]

    breakout_cond = (
        post_or
        & (close > breakout_level)
        & (volume > vol_mult * vol_avg)
        & or_high.notna()
        & vol_avg.notna()
        & breakout_level.notna()
    )

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    session_codes = session_code.to_numpy()
    breakout_arr = breakout_cond.to_numpy()
    us_session_arr = us_session.to_numpy()
    close_arr = close.to_numpy()
    or_low_arr = or_low.to_numpy()

    in_position = False
    entered_session = -1.0
    bars_since_entry = 0

    for i in range(n):
        cur_session = session_codes[i]

        if in_position:
            # ¿cambió de sesión (terminó la sesión) mientras estábamos dentro?
            session_ended = (not us_session_arr[i]) or (cur_session != entered_session)
            if session_ended:
                # cerrar en la barra anterior ya se gestionó; aquí forzamos cierre si aún
                # seguimos abiertos y la sesión terminó sin haber tocado el stop
                exits[i - 1] = True if i > 0 else exits[i - 1]
                in_position = False
                entered_session = -1.0
                bars_since_entry = 0
            else:
                bars_since_entry += 1
                stop_hit = close_arr[i] < or_low_arr[i] if not np.isnan(or_low_arr[i]) else False
                time_hit = bars_since_entry >= hold_max
                if stop_hit or time_hit:
                    exits[i] = True
                    in_position = False
                    entered_session = -1.0
                    bars_since_entry = 0

        if (not in_position) and us_session_arr[i] and breakout_arr[i]:
            entries[i] = True
            in_position = True
            entered_session = cur_session
            bars_since_entry = 0

    # si quedó una posición abierta al final de los datos, ciérrala en la última barra
    if in_position:
        exits[n - 1] = True

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits