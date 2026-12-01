import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "atr_len": (5, 30, "int"),
    "vol_max": (0.3, 2.5, "float"),
    "ret_min": (-0.05, 0.02, "float"),
    "exit_bar": (1, 5, "int"),
}


def _daily_atr_prev(df, atr_len):
    dates = pd.Series(df.index.normalize(), index=df.index)
    g = df.groupby(dates)
    daily = pd.DataFrame({
        "high": g["high"].max(),
        "low": g["low"].min(),
        "close": g["close"].last(),
    })
    prev_close = daily["close"].shift(1)
    tr1 = daily["high"] - daily["low"]
    tr2 = (daily["high"] - prev_close).abs()
    tr3 = (daily["low"] - prev_close).abs()
    daily_tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    daily_atr = daily_tr.rolling(atr_len, min_periods=atr_len).mean()
    # shift(1): el ATR de un día solo queda disponible al cerrar ese día,
    # por lo que una sesión únicamente puede usar el ATR de sesiones previas.
    daily_atr_prev = daily_atr.shift(1)
    return dates, daily_atr_prev


def indicators(df, atr_len, vol_max, ret_min, exit_bar):
    dates = pd.Series(df.index.normalize(), index=df.index)

    # day_open depende solo de la primera barra del día (ya conocida
    # desde el inicio de la sesión, nunca de barras futuras).
    day_open = df.groupby(dates)["open"].transform("first")

    # Rango acumulado (expanding) dentro del día: usa únicamente barras
    # ya cerradas hasta la actual, nunca barras posteriores del mismo día.
    day_high_run = df.groupby(dates)["high"].cummax()
    day_low_run = df.groupby(dates)["low"].cummin()
    day_true_range = day_high_run - day_low_run

    # Retorno de sesión calculado con el close de la barra ACTUAL (no el
    # close final del día vía transform, que filtraría información futura
    # a las barras intermedias).
    day_return = df["close"] / day_open - 1.0

    # Número de barra dentro del día: cumcount no necesita conocer el
    # tamaño total del día, solo cuántas barras ya pasaron.
    day_bar_count = (df.groupby(dates).cumcount() + 1).astype(float)

    _, daily_atr_prev = _daily_atr_prev(df, atr_len)
    atr_prev = dates.map(daily_atr_prev)

    vol_ratio = day_true_range / atr_prev

    # Proxy causal de "última barra de la sesión": se basa solo en la hora
    # de reloj de la barra actual (conocida en el instante en que ocurre),
    # no en comparar con barras futuras del mismo día.
    hour = df.index.hour
    is_last_bar = (hour >= 15).astype(float)

    out = pd.DataFrame(index=df.index)
    out["day_open"] = day_open
    out["day_bar_count"] = day_bar_count
    out["day_return"] = day_return
    out["day_true_range"] = day_true_range
    out["atr_prev"] = atr_prev
    out["vol_ratio"] = vol_ratio
    out["is_last_bar"] = is_last_bar
    return out


def generate_signals(df, atr_len, vol_max, ret_min, exit_bar):
    ind = indicators(df, atr_len, vol_max, ret_min, exit_bar)
    dates = pd.Series(df.index.normalize(), index=df.index)

    is_last_bar = ind["is_last_bar"] > 0.5
    valid_vol = ind["atr_prev"].notna() & (ind["vol_ratio"] < vol_max)
    valid_ret = ind["day_return"] > ret_min

    entries = (is_last_bar & valid_vol & valid_ret).fillna(False)

    # Flag diario (por fecha) de si hubo entrada al cierre de esa sesión.
    daily_entry = entries.groupby(dates).max().sort_index()
    # shift(1) en el eje de fechas (no de filas intradía): "¿hubo entrada
    # en la sesión previa?", información estrictamente pasada.
    daily_entry_prev = daily_entry.shift(1).fillna(False).astype(bool)
    entered_prev_session = dates.map(daily_entry_prev).fillna(False).astype(bool)

    exits = entered_prev_session & (ind["day_bar_count"] == float(exit_bar))

    entries = entries.reindex(df.index).fillna(False).astype(bool)
    exits = exits.reindex(df.index).fillna(False).astype(bool)

    return entries, exits