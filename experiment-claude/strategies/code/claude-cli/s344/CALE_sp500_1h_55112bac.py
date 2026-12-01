import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ma_n": (10, 100, "int"),
    "vol_n": (5, 40, "int"),
    "vol_pct": (0.3, 0.9, "float"),
    "dias_entrada": (0, 3, "int"),
    "stop_pct": (0.01, 0.08, "float"),
}


def _session_keys(df):
    return df.index.normalize()


def _last_bar_of_session_mask(session_keys):
    sk = session_keys.values
    is_last = np.empty(len(sk), dtype=bool)
    is_last[:-1] = sk[:-1] != sk[1:]
    is_last[-1] = True
    return is_last


def _first_bar_of_session_mask(session_keys):
    sk = session_keys.values
    is_first = np.empty(len(sk), dtype=bool)
    is_first[0] = True
    is_first[1:] = sk[1:] != sk[:-1]
    return is_first


def _dias_set(dias_entrada):
    # dias_entrada es un offset entero (0..3) que desplaza una ventana fija
    # de 2 días consecutivos dentro de la semana laboral (lunes=0 ... viernes=4).
    # 0 -> {0,1} lunes/martes, 1 -> {1,2}, 2 -> {2,3}, 3 -> {3,4}
    base = int(round(dias_entrada))
    base = max(0, min(3, base))
    return {base, base + 1}


def indicators(df, ma_n, vol_n, vol_pct, dias_entrada, stop_pct):
    close = df["close"]
    session_keys = _session_keys(df)
    is_last = pd.Series(_last_bar_of_session_mask(session_keys), index=df.index)

    # Precio de cierre de sesión (solo definido en la última barra de cada sesión,
    # propagado hacia adelante para disponer de él en barras posteriores sin usar futuro).
    session_close = close.where(is_last).ffill()
    # El valor relevante para decidir la entrada del día siguiente es el cierre de
    # la sesión previa YA cerrada: se desplaza una posición adicional respecto al
    # último valor conocido para asegurarnos de no leer la sesión en curso.
    prev_session_close = session_close.shift(1)

    ma = prev_session_close.rolling(ma_n, min_periods=ma_n).mean()
    regime_ok = (prev_session_close > ma).astype(float)

    # Volatilidad realizada de los últimos vol_n cierres (barra a barra, ya cerrados)
    ret = close.pct_change()
    realized_vol = ret.rolling(vol_n, min_periods=vol_n).std()
    # Se desplaza una barra para garantizar que, en la barra de entrada, el valor
    # usado corresponde a información ya disponible antes de abrir dicha barra.
    realized_vol_known = realized_vol.shift(1)
    vol_threshold = realized_vol_known.rolling(500, min_periods=vol_n).quantile(vol_pct)

    vol_ok = (realized_vol_known < vol_threshold).astype(float)

    day_of_week = pd.Series(df.index.dayofweek, index=df.index).astype(float)

    out = pd.DataFrame(
        {
            "prev_session_close": prev_session_close,
            "ma": ma,
            "regime_ok": regime_ok,
            "realized_vol_known": realized_vol_known,
            "vol_threshold": vol_threshold,
            "vol_ok": vol_ok,
            "day_of_week": day_of_week,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_n, vol_n, vol_pct, dias_entrada, stop_pct):
    close = df["close"]
    session_keys = _session_keys(df)
    is_first = pd.Series(_first_bar_of_session_mask(session_keys), index=df.index)
    is_last = pd.Series(_last_bar_of_session_mask(session_keys), index=df.index)

    ind = indicators(df, ma_n, vol_n, vol_pct, dias_entrada, stop_pct)

    dias_validos = _dias_set(dias_entrada)
    day_match = pd.Series(df.index.dayofweek, index=df.index).isin(dias_validos)

    condiciones_entrada = (
        is_first
        & day_match
        & (ind["regime_ok"] == 1.0)
        & (ind["vol_ok"] == 1.0)
    )

    entries = condiciones_entrada.fillna(False)

    # Salida base: última barra de la sesión de entrada.
    # Se identifica la sesión de cada entrada y se marca su última barra como salida.
    session_keys_arr = session_keys.values
    entry_sessions = set(session_keys_arr[entries.values])
    exit_by_session_end = pd.Series(
        [sk in entry_sessions and last for sk, last in zip(session_keys_arr, is_last.values)],
        index=df.index,
    )

    # Salida por stop intradía: una vez dentro de una sesión en la que se entró,
    # si el cierre cae más de stop_pct por debajo del precio de entrada (precio
    # de la propia barra de entrada), se sale en esa barra.
    entry_price = close.where(entries).reindex(df.index)
    # Propaga el precio de entrada solo dentro de la misma sesión (hasta la última barra inclusive)
    entry_price_session = entry_price.groupby(session_keys).ffill()
    # Solo aplica dentro de sesiones donde hubo entrada
    in_entry_session = pd.Series(session_keys.isin(entry_sessions), index=df.index)
    stop_hit = (
        in_entry_session
        & entry_price_session.notna()
        & (close < entry_price_session * (1.0 - stop_pct))
    )

    exits = (exit_by_session_end | stop_hit).fillna(False)

    return entries, exits