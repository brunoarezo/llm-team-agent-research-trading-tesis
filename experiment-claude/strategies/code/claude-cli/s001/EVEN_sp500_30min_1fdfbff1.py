import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "sma_periodo": (100, 300, "int"),
    "ret_umbral_pct": (-2.0, -0.1, "float"),
}


def indicators(df, sma_periodo, ret_umbral_pct):
    close = df["close"]

    # Identificación de barras de apertura (09:30) y cierre (15:30->16:00)
    # de la sesión regular de EE. UU. a partir de la hora del índice.
    is_first_bar = (df.index.hour == 9) & (df.index.minute == 30)
    is_last_bar = (df.index.hour == 15) & (df.index.minute == 30)

    # Clave de día natural para agrupar barras de una misma sesión.
    date_key = df.index.normalize()

    # Close de la primera barra de cada sesión, propagado hacia adelante
    # (causal: solo usa información ya conocida dentro del mismo día).
    first_bar_close = close.where(is_first_bar)
    session_open_close = first_bar_close.groupby(date_key).ffill()

    # Retorno acumulado de la sesión regular hasta la barra actual.
    session_return = close / session_open_close - 1.0

    # Filtro de régimen: media móvil simple sobre el cierre (causal, trailing).
    sma = close.rolling(window=sma_periodo, min_periods=sma_periodo).mean()

    out = pd.DataFrame(index=df.index)
    out["session_open_close"] = session_open_close
    out["session_return"] = session_return
    out["sma"] = sma
    out["is_first_bar"] = is_first_bar.astype(int)
    out["is_last_bar"] = is_last_bar.astype(int)
    return out


def generate_signals(df, sma_periodo, ret_umbral_pct):
    ind = indicators(df, sma_periodo, ret_umbral_pct)

    close = df["close"]
    ret_umbral = ret_umbral_pct / 100.0

    is_first_bar = ind["is_first_bar"] == 1
    is_last_bar = ind["is_last_bar"] == 1

    not_forced_selloff = ind["session_return"] > ret_umbral
    regime_ok = close > ind["sma"]

    entries = is_last_bar & not_forced_selloff & regime_ok
    exits = is_first_bar

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits