import pandas as pd
import numpy as np

PARAM_SPACE = {
    "pos_max": (0.15, 0.50, "float"),
    "hold_bars": (2, 8, "int"),
    "stop_atr": (0.5, 3.0, "float"),
    "atr_period": (7, 21, "int"),
    "open_hour": (7, 10, "int"),
}


def _session_id(index):
    # Identifica la sesión de trading (día calendario) de cada barra.
    return pd.Series(index.date, index=index)


def indicators(df, pos_max, hold_bars, stop_atr, atr_period, open_hour):
    idx = df.index
    session = _session_id(idx)

    # Rango high/low y cierre de cada sesión, calculado solo con barras ya cerradas.
    grp = df.groupby(session)
    sess_high = grp["high"].cummax()
    sess_low = grp["low"].cummin()

    # Último close conocido de la sesión anterior y su rango, propagado hacia
    # adelante sin usar información futura: se toma el último valor de la
    # sesión anterior completa (day shift por groupby, sin shift(-n)).
    daily_close = df["close"].groupby(session).last()
    daily_high = df["high"].groupby(session).max()
    daily_low = df["low"].groupby(session).min()

    daily_pos = (daily_close - daily_low) / (daily_high - daily_low).replace(0, np.nan)
    # Se desplaza un día calendario hacia adelante: el valor "prev_session_pos"
    # disponible en la sesión actual es el de la sesión anterior (dato pasado).
    prev_session_pos = daily_pos.shift(1)

    session_series = pd.Series(session.values, index=idx)
    prev_pos_by_bar = session_series.map(prev_session_pos)

    # ATR(14) clásico, solo con datos pasados.
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()

    hour = pd.Series(idx.hour, index=idx)
    # Primera barra de la sesión con hora >= open_hour (barra de apertura ya cerrada).
    is_open_bar = (hour >= open_hour) & (~(hour >= open_hour)).groupby(session).cummax().shift(1).fillna(True)
    # Simplificación robusta: marca la primera barra de cada sesión cuya hora >= open_hour.
    cand = hour >= open_hour
    first_open_bar = cand & (~cand.groupby(session).cummax().shift(1).fillna(False))

    out = pd.DataFrame(index=idx)
    out["prev_session_pos"] = prev_pos_by_bar
    out["atr"] = atr
    out["is_open_bar"] = first_open_bar.astype(float)
    out["sess_high"] = sess_high
    out["sess_low"] = sess_low
    return out


def generate_signals(df, pos_max, hold_bars, stop_atr, atr_period, open_hour):
    ind = indicators(df, pos_max, hold_bars, stop_atr, atr_period, open_hour)

    entries = (
        (ind["prev_session_pos"] < pos_max)
        & (ind["is_open_bar"] > 0.5)
        & ind["prev_session_pos"].notna()
        & ind["atr"].notna()
    )

    entries = entries.fillna(False)
    entries_arr = entries.to_numpy()
    close = df["close"].to_numpy()
    atr_arr = ind["atr"].to_numpy()
    n = len(df)

    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    stop_price = np.nan

    for i in range(n):
        if not in_position and entries_arr[i]:
            in_position = True
            entry_idx = i
            entry_price = close[i]
            stop_price = entry_price - stop_atr * atr_arr[i] if not np.isnan(atr_arr[i]) else -np.inf
            continue

        if in_position:
            bars_held = i - entry_idx
            hit_stop = close[i] < stop_price
            hit_time = bars_held >= hold_bars
            if hit_stop or hit_time:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                stop_price = np.nan

    exits = pd.Series(exits_arr, index=df.index)
    # Evita entrar de nuevo en la misma barra en que se sale.
    entries = entries & (~exits)

    return entries, exits