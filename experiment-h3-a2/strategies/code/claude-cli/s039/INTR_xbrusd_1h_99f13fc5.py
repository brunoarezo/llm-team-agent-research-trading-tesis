import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (13, 16, "int"),   # hora (UTC) de la barra de referencia dentro de la ventana 13-16
    "hora_salida": (17, 20, "int"),    # hora (UTC) de la barra de salida programada dentro de 17-20
    "atr_n": (5, 30, "int"),           # nº de barras para el ATR
    "k_atr": (0.1, 3.0, "float"),      # múltiplo de ATR exigido al desplazamiento acumulado
    "frac_rango": (0.5, 0.9, "float"), # fracción mínima del rango de la barra en la que debe cerrar el precio
}

# Hora fija (UTC) que marca la apertura de la sesión americana / inicio de la ventana
# de referencia (13:00-16:00 UTC). Es un ancla temporal fija del patrón, no un parámetro libre.
_SESSION_OPEN_HOUR = 13


def _session_date(df):
    # Clave de día causal (no usa información futura, solo agrupa por fecha calendario UTC).
    return df.index.normalize()


def indicators(df, hora_entrada, hora_salida, atr_n, k_atr, frac_rango):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    day_key = _session_date(df)
    hour = df.index.hour

    # --- True Range / ATR: solo usan la barra actual y el cierre PREVIO (causal) ---
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    # --- Apertura de la sesión americana: valor fijado en la barra de la hora de
    # apertura y propagado SOLO hacia adelante (ffill) dentro del mismo día.
    # Antes de esa hora el valor es NaN: nunca se usa un dato posterior. ---
    session_open_raw = open_.where(hour == _SESSION_OPEN_HOUR)
    session_open = session_open_raw.groupby(day_key).ffill()

    # --- Desplazamiento acumulado (en precio) desde la apertura americana hasta la
    # barra actual, y umbral en unidades de ATR. Ambos son causales: dependen solo
    # de session_open (ya propagado sin mirar al futuro) y de la barra actual. ---
    ret_price = close - session_open
    umbral_price = k_atr * atr

    # --- Posición del cierre dentro del rango de la propia barra (causal, misma barra) ---
    rango = (high - low)
    rango_pos = np.where(rango > 0, (close - low) / rango.replace(0, np.nan), 0.5)
    rango_pos = pd.Series(rango_pos, index=df.index).fillna(0.5)

    out = pd.DataFrame(
        {
            "tr": tr,
            "atr": atr,
            "session_open": session_open,
            "ret_price": ret_price,
            "umbral_price": umbral_price,
            "rango_pos": rango_pos,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_entrada, hora_salida, atr_n, k_atr, frac_rango):
    ind = indicators(df, hora_entrada, hora_salida, atr_n, k_atr, frac_rango)
    hour = df.index.hour
    day_key = _session_date(df)

    close = df["close"]
    low = df["low"]

    ret_price = ind["ret_price"]
    umbral_price = ind["umbral_price"]
    rango_pos = ind["rango_pos"]

    is_entry_hour = hour == hora_entrada
    is_exit_hour = hour == hora_salida

    cond_desplazamiento = ret_price > umbral_price  # positivo y por encima de k_atr*ATR
    cond_tercio_superior = rango_pos >= frac_rango

    entries = (
        is_entry_hour
        & ret_price.notna()
        & umbral_price.notna()
        & cond_desplazamiento
        & cond_tercio_superior
    ).fillna(False)

    # Mínimo de la barra de entrada, propagado SOLO hacia adelante dentro del mismo
    # día (causal): antes de la entrada es NaN, y no se reinicia hasta el día siguiente.
    entry_low_raw = low.where(entries)
    entry_low_ffill = entry_low_raw.groupby(day_key).ffill()

    stop_exit = (close < entry_low_ffill).fillna(False)

    exits = (is_exit_hour | stop_exit).fillna(False)

    # No permitir salida en la misma barra de entrada (el cierre siempre respeta su
    # propio mínimo), y asegurar tipos booleanos limpios.
    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits