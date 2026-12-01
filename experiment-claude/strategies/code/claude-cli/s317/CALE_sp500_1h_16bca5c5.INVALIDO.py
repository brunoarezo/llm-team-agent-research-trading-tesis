import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (5, 60, "int"),        # ventana de la media móvil de tendencia (barras horarias)
    "ret_thr": (-0.02, 0.01, "float"),  # umbral de retorno del lunes anterior (0 = solo lunes negativo)
    "hold_bars": (1, 8, "int"),    # barras de permanencia tras la entrada del martes
    "stop_atr": (0.5, 4.0, "float"),  # múltiplo de ATR14 bajo el mínimo de la sesión del martes
}


def _session_helpers(df):
    """Estructuras auxiliares de sesión (día calendario), sin usar información futura
    en el valor final de ninguna señal: is_last_bar solo indica el cierre de sesión
    (evento estructural conocido de antemano por el horario de mercado)."""
    dates = df.index.normalize()
    # última marca temporal de cada día calendario (frontera de sesión conocida por horario de mercado)
    day_last_ts = pd.Series(df.index, index=df.index).groupby(dates).transform("max")
    is_last_bar = (df.index == day_last_ts)
    dow = df.index.dayofweek  # 0=lunes, 1=martes, ...
    return dates, is_last_bar, dow


def indicators(df, ma_n, ret_thr, hold_bars, stop_atr):
    ma_n = int(round(ma_n))
    hold_bars = int(round(hold_bars))

    close = df["close"]
    dates, is_last_bar, dow = _session_helpers(df)

    # --- cierre de cada sesión ya cerrada, sin mirar hacia adelante dentro del día ---
    close_at_session_end = close.where(is_last_bar)
    daily_close = close_at_session_end.dropna().copy()
    daily_close.index = pd.DatetimeIndex(daily_close.index).normalize()

    daily_ret = daily_close.pct_change()
    daily_dow = daily_close.index.dayofweek
    monday_ret_only = daily_ret.where(daily_dow == 0)

    # el retorno del lunes solo está disponible a partir de la sesión SIGUIENTE
    # (shift positivo = usa solo información pasada, nunca futura)
    monday_ret_delayed = monday_ret_only.shift(1).ffill()

    hourly_dates = pd.Series(dates, index=df.index)
    monday_ret = hourly_dates.map(monday_ret_delayed)

    # --- media móvil de tendencia ---
    ma = close.rolling(ma_n).mean()

    # --- ATR(14) clásico ---
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14).mean()

    # --- mínimo acumulado dentro de la sesión (running min, nunca mira adelante) ---
    day_low_running = df["low"].groupby(dates).cummin()

    out = pd.DataFrame(index=df.index)
    out["monday_ret"] = monday_ret
    out["ma"] = ma
    out["atr"] = atr
    out["day_low_running"] = day_low_running
    out["is_tuesday_close"] = (is_last_bar & (dow == 1)).astype(int)
    return out


def generate_signals(df, ma_n, ret_thr, hold_bars, stop_atr):
    hold_bars = int(round(hold_bars))
    if hold_bars < 1:
        hold_bars = 1

    ind = indicators(df, ma_n, ret_thr, hold_bars, stop_atr)

    close_v = df["close"].values
    is_tue_close = ind["is_tuesday_close"].values.astype(bool)
    monday_ret_v = ind["monday_ret"].values
    ma_v = ind["ma"].values
    atr_v = ind["atr"].values
    day_low_v = ind["day_low_running"].values

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0
    stop_level = -np.inf

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            hit_stop = close_v[i] < stop_level
            time_exit = bars_in_trade >= hold_bars
            if hit_stop or time_exit:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0
                stop_level = -np.inf
            continue

        if not is_tue_close[i]:
            continue
        if np.isnan(monday_ret_v[i]) or np.isnan(ma_v[i]) or np.isnan(atr_v[i]):
            continue

        weak_monday = monday_ret_v[i] < ret_thr
        above_trend = close_v[i] > ma_v[i]

        if weak_monday and above_trend:
            entries.iloc[i] = True
            in_position = True
            bars_in_trade = 0
            stop_level = day_low_v[i] - stop_atr * atr_v[i]

    return entries, exits