import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "b": (0.0, 0.4, "float"),
    "r": (0.2, 1.2, "float"),
    "t": (0.5, 3.5, "float"),
    "asian_end_hour": (5, 9, "int"),
    "us_end_hour": (19, 23, "int"),
}


def _atr(df, window):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(window, min_periods=window).mean()


def indicators(df, b, r, t, asian_end_hour, us_end_hour):
    hour = df.index.hour
    day = df.index.normalize()

    asian_mask = hour < asian_end_hour

    # ATR diario aproximado: ATR horario * sqrt(24), calculado con datos ya conocidos.
    atr_hourly = _atr(df, 14)
    atr_daily_equiv = atr_hourly * math.sqrt(24.0)

    asian_high = pd.Series(np.where(asian_mask, df["high"], np.nan), index=df.index)
    asian_low = pd.Series(np.where(asian_mask, df["low"], np.nan), index=df.index)

    asian_high_g = asian_high.groupby(day).transform(
        lambda s: s.expanding().max()
    )
    asian_low_g = asian_low.groupby(day).transform(
        lambda s: s.expanding().min()
    )

    # Congelar el rango asiático del día una vez terminada la ventana asiática:
    # forward-fill dentro del día usando solo valores ya observados (sin bfill).
    asian_high_frozen = asian_high_g.groupby(day).ffill()
    asian_low_frozen = asian_low_g.groupby(day).ffill()

    asian_range = asian_high_frozen - asian_low_frozen
    asian_mid = (asian_high_frozen + asian_low_frozen) / 2.0

    breakout_level = asian_high_frozen + b * atr_daily_equiv
    range_ok = asian_range < (r * atr_daily_equiv)

    running_max = df["high"].groupby(day).transform(lambda s: s.expanding().max())

    out = pd.DataFrame(index=df.index)
    out["hour"] = hour
    out["atr_hourly"] = atr_hourly
    out["atr_daily_equiv"] = atr_daily_equiv
    out["asian_high"] = asian_high_frozen
    out["asian_low"] = asian_low_frozen
    out["asian_range"] = asian_range
    out["asian_mid"] = asian_mid
    out["breakout_level"] = breakout_level
    out["range_ok"] = range_ok
    out["running_max"] = running_max
    return out


def generate_signals(df, b, r, t, asian_end_hour, us_end_hour):
    ind = indicators(df, b, r, t, asian_end_hour, us_end_hour)
    day = df.index.normalize()
    hour = ind["hour"]

    post_asian = hour >= asian_end_hour
    us_session = hour < us_end_hour

    valid_setup = (
        ind["range_ok"]
        & post_asian
        & us_session
        & ind["asian_high"].notna()
        & ind["asian_low"].notna()
        & ind["atr_daily_equiv"].notna()
    )

    breakout_signal = valid_setup & (df["close"] > ind["breakout_level"])

    # Máximo una entrada por día: solo la primera barra del día que cumple la condición.
    already_triggered_today = breakout_signal.groupby(day).cumsum()
    entries = breakout_signal & (already_triggered_today == 1)

    # Estado de "en operación" desde la entrada hasta el cierre, para calcular
    # el trailing stop y el stop de ruptura fallida sin usar información futura.
    in_trade = pd.Series(False, index=df.index)
    trade_day = pd.Series(pd.NaT, index=df.index)
    running_high_since_entry = pd.Series(np.nan, index=df.index)

    active = False
    entry_day = None
    trade_max = np.nan

    in_trade_arr = np.zeros(len(df), dtype=bool)
    trade_max_arr = np.full(len(df), np.nan)

    entries_arr = entries.values
    highs = df["high"].values
    closes = df["close"].values
    days_arr = day.values
    hours_arr = hour.values
    asian_mid_arr = ind["asian_mid"].values
    atr_hourly_arr = ind["atr_hourly"].values

    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if active:
            # actualizar máximo de la operación con el high actual (ya conocido en esta barra)
            if np.isnan(trade_max) or highs[i] > trade_max:
                trade_max = highs[i]
            in_trade_arr[i] = True
            trade_max_arr[i] = trade_max

            exit_now = False
            # fin de sesión estadounidense
            if hours_arr[i] >= us_end_hour:
                exit_now = True
            # cambio de día sin haber cerrado (seguridad)
            if days_arr[i] != entry_day:
                exit_now = True
            # stop de ruptura fallida: cierre por debajo del punto medio del rango asiático
            if not np.isnan(asian_mid_arr[i]) and closes[i] < asian_mid_arr[i]:
                exit_now = True
            # trailing stop basado en ATR horario
            if not np.isnan(atr_hourly_arr[i]) and not np.isnan(trade_max):
                if closes[i] < (trade_max - t * atr_hourly_arr[i]):
                    exit_now = True

            if exit_now:
                exits_arr[i] = True
                active = False
                trade_max = np.nan
                entry_day = None
        else:
            if entries_arr[i]:
                active = True
                entry_day = days_arr[i]
                trade_max = highs[i]
                in_trade_arr[i] = True
                trade_max_arr[i] = trade_max

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits