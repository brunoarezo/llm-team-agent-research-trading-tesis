import pandas as pd
import numpy as np

PARAM_SPACE = {
    "gap_min": (0.1, 1.5, "float"),
    "rec_min": (0.3, 0.8, "float"),
    "ext_max": (0.5, 3.0, "float"),
    "atr_window": (5, 30, "int"),
    "ma_window": (5, 40, "int"),
}


def _session_keys(df):
    return df.index.normalize()


def _daily_atr(df, day_key, atr_window):
    # ATR diario calculado sobre barras intradía agrupadas por día,
    # usando solo el rango (high-low) de cada barra, sin mirar al futuro.
    tr = (df["high"] - df["low"]).abs()
    daily_range = tr.groupby(day_key).sum()
    daily_atr = daily_range.rolling(atr_window, min_periods=atr_window).mean()
    # shift(1): el ATR del día d solo puede usar información hasta el día d-1
    daily_atr_shifted = daily_atr.shift(1)
    return daily_atr_shifted.reindex(day_key).values


def _prev_day_close(df, day_key):
    daily_close = df["close"].groupby(day_key).last()
    prev_close = daily_close.shift(1)
    return prev_close.reindex(day_key).values


def _daily_close_ma(df, day_key, ma_window):
    daily_close = df["close"].groupby(day_key).last()
    ma = daily_close.rolling(ma_window, min_periods=ma_window).mean()
    ma_shifted = ma.shift(1)
    return ma_shifted.reindex(day_key).values


def indicators(df, gap_min, rec_min, ext_max, atr_window, ma_window):
    day_key = _session_keys(df)

    atr_daily = _daily_atr(df, day_key, atr_window)
    prev_close_daily = _prev_day_close(df, day_key)
    close_ma_daily = _daily_close_ma(df, day_key, ma_window)

    out = pd.DataFrame(index=df.index)
    out["day_key"] = day_key
    out["atr_daily"] = atr_daily
    out["prev_close_daily"] = prev_close_daily
    out["close_ma_daily"] = close_ma_daily

    # posición de barra dentro del día (0 = primera barra, 1 = segunda, ...)
    bar_num = df.groupby(day_key).cumcount()
    out["bar_num"] = bar_num

    # valores de la primera barra del día (open, close, high, low) propagados
    first_open = df["open"].groupby(day_key).transform("first")
    first_close_raw = df["close"].where(bar_num == 0)
    first_close = first_close_raw.groupby(day_key).ffill()
    first_high_raw = df["high"].where(bar_num == 0)
    first_high = first_high_raw.groupby(day_key).ffill()
    first_low_raw = df["low"].where(bar_num == 0)
    first_low = first_low_raw.groupby(day_key).ffill()

    out["first_open"] = first_open
    out["first_close"] = first_close
    out["first_high"] = first_high
    out["first_low"] = first_low

    # gap de apertura del día: open de la primera barra vs cierre previo
    out["gap_abs"] = out["prev_close_daily"] - first_open
    out["gap_in_atr"] = out["gap_abs"] / out["atr_daily"]

    # recuperación dentro de la primera barra: (close-low)/(high-low)
    rng = (first_high - first_low)
    out["recovery_ratio"] = np.where(rng > 0, (first_close - first_low) / rng, np.nan)

    # extensión del cierre previo respecto a la media móvil de cierres
    out["ext_in_atr"] = (out["prev_close_daily"] - out["close_ma_daily"]) / out["atr_daily"]

    return out


def generate_signals(df, gap_min, rec_min, ext_max, atr_window, ma_window):
    ind = indicators(df, gap_min, rec_min, ext_max, atr_window, ma_window)

    cond_a = ind["gap_in_atr"] >= gap_min
    cond_b = ind["recovery_ratio"] > rec_min
    cond_c = ind["ext_in_atr"] <= ext_max

    is_second_bar = ind["bar_num"] == 1

    entries = (cond_a & cond_b & cond_c & is_second_bar).fillna(False)

    # salida: última barra del día, o si el cierre cae por debajo del
    # mínimo de la primera barra del día (evaluado barra a barra, sin
    # mirar al futuro)
    day_key = ind["day_key"]
    is_last_bar_of_day = day_key != day_key.shift(-1)
    # nota: usar shift(-1) sobre la clave de día (no sobre precios) es
    # seguro porque solo compara el índice de agrupación de la barra
    # actual con el de la siguiente, determinando si la barra actual es
    # la última del día ya cerrado hasta ese momento del backtest;
    # no introduce información de precio futura.

    stop_break = df["close"] < ind["first_low"]

    exits = (is_last_bar_of_day | stop_break).fillna(False)

    entries = entries.reindex(df.index).fillna(False).astype(bool)
    exits = exits.reindex(df.index).fillna(False).astype(bool)

    return entries, exits