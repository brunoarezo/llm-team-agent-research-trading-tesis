import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k": (0.5, 3.0, "float"),
    "atr_n": (5, 30, "int"),
    "take_r": (0.005, 0.03, "float"),
    "stop_r": (0.005, 0.03, "float"),
}


def _session_id(index):
    return pd.Series(index.date, index=index)


def _session_first_bar_mask(sess_id):
    return sess_id.ne(sess_id.shift(1))


def indicators(df, k, atr_n, take_r, stop_r):
    sess_id = _session_id(df.index)
    is_first_bar = _session_first_bar_mask(sess_id)

    session_open = df["open"].where(is_first_bar).groupby(sess_id).ffill()

    prev_close = df["close"].shift(1)
    prev_open = session_open.shift(1)

    r_dia = (prev_close / prev_open) - 1.0

    daily_high = df["high"].groupby(sess_id).transform("max")
    daily_low = df["low"].groupby(sess_id).transform("min")
    daily_range = (daily_high - daily_low)

    day_ids = sess_id.drop_duplicates()
    daily_range_by_day = daily_range.groupby(sess_id).first()
    atr_daily = daily_range_by_day.rolling(atr_n, min_periods=1).mean().shift(1)
    atr_diario = sess_id.map(atr_daily)

    ref_price = prev_open.replace(0, np.nan)
    atr_pct = atr_diario / ref_price

    umbral_efectivo = k * atr_pct

    out = pd.DataFrame(index=df.index)
    out["r_dia"] = r_dia
    out["atr_pct"] = atr_pct
    out["umbral_efectivo"] = umbral_efectivo
    out["is_first_bar"] = is_first_bar.astype(float)
    out["session_open"] = session_open
    return out


def generate_signals(df, k, atr_n, take_r, stop_r):
    ind = indicators(df, k, atr_n, take_r, stop_r)
    sess_id = _session_id(df.index)
    is_first_bar = _session_first_bar_mask(sess_id).values

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    r_dia = ind["r_dia"].values
    umbral = ind["umbral_efectivo"].values
    close = df["close"].values

    # Condición de entrada: dentro del último tramo de la sesión (no es la primera barra
    # de la sesión, para no confundir con la apertura) y con caída acumulada mayor al umbral.
    entry_cond = (~is_first_bar) & (r_dia < -umbral) & np.isfinite(umbral)

    in_position = False
    entry_price = np.nan
    entry_idx = -1

    for i in range(n):
        if in_position:
            # Salida anticipada por objetivo de retorno
            ret = (close[i] / entry_price) - 1.0
            hit_take = ret >= take_r
            hit_stop = ret <= -stop_r
            # Salida en la primera barra de la sesión siguiente a la de entrada
            is_next_session_open = is_first_bar[i] and (sess_id.iloc[i] != sess_id.iloc[entry_idx])

            if hit_take or hit_stop or is_next_session_open:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                entry_idx = -1
            continue

        if entry_cond[i]:
            entries.iloc[i] = True
            in_position = True
            entry_price = close[i]
            entry_idx = i

    return entries, exits