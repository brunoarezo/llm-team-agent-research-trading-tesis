import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre": (18, 22, "int"),
    "hora_apertura": (12, 16, "int"),
    "umbral_capitulacion": (0.5, 3.0, "float"),
    "atr_n": (5, 30, "int"),
    "hold_bars": (12, 24, "int"),
}


def _bars_since_last_true(bool_series):
    # Cuenta barras transcurridas desde la última vez que bool_series fue True.
    # Solo usa información pasada (acumulado hacia adelante en el tiempo).
    n = len(bool_series)
    idx_arr = np.arange(n)
    true_idx = np.where(bool_series.values, idx_arr, -1)
    running_max = np.maximum.accumulate(true_idx)
    bars_since = idx_arr - running_max
    result = pd.Series(bars_since.astype(float), index=bool_series.index)
    result[running_max < 0] = np.nan
    return result


def _session_context(df, hora_cierre, hora_apertura, atr_n):
    hour = pd.Series(df.index.hour, index=df.index)
    date = pd.Series(df.index.date, index=df.index)

    # Open de la barra de apertura de sesión, propagado (ffill causal) hacia
    # adelante dentro del mismo día calendario para que esté disponible en la
    # barra de cierre de sesión posterior del mismo día.
    open_at_apertura = df["open"].where(hour == hora_apertura)
    session_open = open_at_apertura.groupby(date).transform(lambda s: s.ffill())

    # El cierre de sesión es el close de la propia barra de cierre; ya está
    # materializado en el momento en que evaluamos esa barra.
    session_close = df["close"]

    session_return = session_close / session_open - 1.0

    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    atr_pct = atr / df["close"]

    return hour, session_return, atr_pct


def indicators(df, hora_cierre, hora_apertura, umbral_capitulacion, atr_n, hold_bars):
    hour, session_return, atr_pct = _session_context(df, hora_cierre, hora_apertura, atr_n)

    umbral_linea = -umbral_capitulacion * atr_pct

    out = pd.DataFrame(index=df.index)
    out["hour"] = hour
    out["session_return"] = session_return
    out["atr_pct"] = atr_pct
    out["umbral_capitulacion_linea"] = umbral_linea
    out["es_cierre_sesion"] = (hour == hora_cierre).astype(float)
    out["es_apertura_sesion"] = (hour == hora_apertura).astype(float)
    return out


def generate_signals(df, hora_cierre, hora_apertura, umbral_capitulacion, atr_n, hold_bars):
    hour, session_return, atr_pct = _session_context(df, hora_cierre, hora_apertura, atr_n)

    es_cierre = (hour == hora_cierre)
    condicion_no_capitulacion = session_return > (-umbral_capitulacion * atr_pct)

    entries = es_cierre & session_return.notna() & atr_pct.notna() & condicion_no_capitulacion
    entries = entries.fillna(False)

    bars_since_entry = _bars_since_last_true(entries)

    es_apertura = (hour == hora_apertura)
    salida_por_reapertura = es_apertura & (bars_since_entry >= 1)
    salida_por_tiempo = bars_since_entry == hold_bars

    exits = (salida_por_reapertura | salida_por_tiempo) & bars_since_entry.notna()
    exits = exits.fillna(False)

    return entries, exits