import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (14.0, 16.0, "float"),   # hora (24h) del cierre de barra objetivo, dentro de la última hora de sesión
    "umbral_caida": (0.5, 3.0, "float"),     # caída intradía exigida, en desv. típicas del retorno de sesión
    "ventana_vol": (10, 60, "int"),          # nº de sesiones para estimar la volatilidad de referencia
    "hold_bars": (1, 15, "int"),             # barras de 30min que se mantiene la posición
}


def _session_context(df, ventana_vol):
    """Construye, sin usar información futura, el retorno intradía acumulado
    desde la primera barra cerrada de cada sesión y el umbral de volatilidad
    (desv. típica del retorno completo de sesión) estimado SOLO con sesiones
    ya finalizadas antes de la sesión en curso."""
    idx = df.index
    close = df["close"]

    session_date = pd.Series(idx.date, index=idx)

    # Retorno intradía: close actual vs close de la primera barra ya cerrada
    # de esa misma sesión (transform('first') solo usa la barra inicial de
    # la sesión, que siempre ocurre antes que las demás barras del día).
    first_close = close.groupby(session_date).transform("first")
    session_return = close / first_close - 1.0

    # Resumen por sesión (una fila por día) para calibrar la volatilidad.
    grp = close.groupby(session_date)
    daily = pd.DataFrame({
        "first_close": grp.first(),
        "last_close": grp.last(),
    }).sort_index()
    daily["session_ret"] = daily["last_close"] / daily["first_close"] - 1.0

    min_p = max(5, int(ventana_vol) // 2)
    daily["vol"] = daily["session_ret"].rolling(int(ventana_vol), min_periods=min_p).std()
    # Desplazamos una sesión: el umbral de la sesión D solo puede usar
    # sesiones COMPLETAS anteriores a D (nunca la sesión en curso).
    daily["vol_shifted"] = daily["vol"].shift(1)

    vol_sigma = session_date.map(daily["vol_shifted"])
    vol_sigma.index = idx

    minute_of_day = idx.hour * 60 + idx.minute

    return session_return, vol_sigma, minute_of_day


def indicators(df, hora_entrada, umbral_caida, ventana_vol, hold_bars):
    session_return, vol_sigma, minute_of_day = _session_context(df, ventana_vol)

    entry_minute = int(round(hora_entrada * 60 / 30) * 30)
    is_entry_bar = (minute_of_day == entry_minute).astype(int)

    threshold_level = -float(umbral_caida) * vol_sigma
    z_score = session_return / vol_sigma.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["session_return"] = session_return
    out["vol_sigma"] = vol_sigma
    out["threshold_level"] = threshold_level
    out["z_score"] = z_score
    out["minute_of_day"] = minute_of_day
    out["is_entry_bar"] = is_entry_bar
    return out


def generate_signals(df, hora_entrada, umbral_caida, ventana_vol, hold_bars):
    ind = indicators(df, hora_entrada, umbral_caida, ventana_vol, hold_bars)

    valid = ind["vol_sigma"].notna()
    cond_drop = ind["session_return"] < ind["threshold_level"]
    is_entry_bar = ind["is_entry_bar"] == 1

    entries = (is_entry_bar & cond_drop & valid).fillna(False).astype(bool)

    exits = entries.shift(int(hold_bars)).fillna(False).astype(bool)

    return entries, exits