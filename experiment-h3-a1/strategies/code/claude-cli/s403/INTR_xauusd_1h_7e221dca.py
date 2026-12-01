import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_ini": (8, 18, "int"),
    "ventana_horas": (2, 8, "int"),
    "desv_umbral": (0.2, 2.5, "float"),
    "atr_len": (10, 60, "int"),
    "hold_bars": (1, 6, "int"),
}


def _session_vwap(df):
    # Agrupa por día calendario usando una Serie de fechas (no el índice),
    # evitando cualquier operación de shift/resample sobre un DatetimeIndex
    # sin frecuencia definida.
    day_key = pd.Series(df.index.date, index=df.index)
    pv = df["close"] * df["volume"]
    cum_pv = pv.groupby(day_key).cumsum()
    cum_vol = df["volume"].groupby(day_key).cumsum()
    vwap = cum_pv / cum_vol.replace(0.0, np.nan)
    return vwap, day_key


def _atr(df, atr_len):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=atr_len, min_periods=atr_len).mean()
    return atr


def indicators(df, hora_ini, ventana_horas, desv_umbral, atr_len, hold_bars):
    vwap, day_key = _session_vwap(df)
    atr = _atr(df, atr_len)

    atr_safe = atr.replace(0.0, np.nan)
    deviation = (df["close"] - vwap) / atr_safe

    hour = pd.Series(df.index.hour, index=df.index)
    hora_fin = hora_ini + ventana_horas
    in_window = (hour >= hora_ini) & (hour < hora_fin)

    out = pd.DataFrame(index=df.index)
    out["vwap_sesion"] = vwap
    out["atr"] = atr
    out["desviacion_vwap_atr"] = deviation
    out["en_ventana"] = in_window.astype(float)
    return out


def generate_signals(df, hora_ini, ventana_horas, desv_umbral, atr_len, hold_bars):
    vwap, day_key = _session_vwap(df)
    atr = _atr(df, atr_len)
    atr_safe = atr.replace(0.0, np.nan)
    deviation = (df["close"] - vwap) / atr_safe

    hour = pd.Series(df.index.hour, index=df.index)
    hora_fin = hora_ini + ventana_horas
    in_window = (hour >= hora_ini) & (hour < hora_fin)

    valid = atr.notna() & vwap.notna()

    entries = in_window & valid & (deviation < -desv_umbral)
    entries = entries.fillna(False)

    # Recuperación del VWAP de la sesión.
    recovery_exit = (df["close"] >= vwap) & vwap.notna()
    recovery_exit = recovery_exit.fillna(False)

    # Cierre forzado tras hold_bars barras desde la entrada (desplazamiento
    # posicional puro, sin depender de frecuencia del índice).
    hold_exit = entries.shift(hold_bars, fill_value=False)
    hold_exit = hold_exit.astype(bool)

    # Cierre forzado en la última barra del día de calendario.
    next_day = day_key.shift(-1)
    last_bar_of_day = (day_key != next_day) | next_day.isna()
    last_bar_of_day = last_bar_of_day.fillna(True)

    exits = recovery_exit | hold_exit | last_bar_of_day

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits