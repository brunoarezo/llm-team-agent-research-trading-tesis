import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_period": (20, 200, "int"),
    "ret_threshold": (-0.01, 0.01, "float"),
}

# --- Constantes estructurales fijas (NO son parámetros libres/optimizables) ---
# Hora fija de cierre de la sesión de contado (NASDAQ ~16:00 hora local del
# índice). Es información de calendario conocida de antemano -no derivada de
# barras futuras-, exactamente igual que un trader sabe a qué hora cierra el
# mercado sin necesidad de ver la vela de mañana. Se usa solo para reconocer,
# con datos de la propia barra, cuál es la última barra horaria de cada
# sesión; no se usa nunca información de la barra t+1.
_CLOSE_HOUR = 15


def _session_building_blocks(df):
    # Fecha de cada barra: dato propio de la fila, nunca futuro.
    session_date = pd.Series(df.index.date, index=df.index)

    # Primera barra de cada sesión: comparación con la barra ANTERIOR
    # (shift(1)), es decir, solo pasado -> causal.
    is_session_open_bar = session_date.ne(session_date.shift(1))
    session_id = is_session_open_bar.cumsum()

    # Apertura de la sesión en curso: 'first' de cada grupo solo depende de
    # la primera fila de ese grupo, que por construcción siempre está en la
    # posición <= la fila actual -> no usa información futura.
    session_open_price = df.groupby(session_id)["open"].transform("first")

    # Última barra horaria de la sesión de contado: se detecta con la hora
    # de la PROPIA barra (constante fija de calendario, cero dependencia de
    # otras filas), nunca comparando con la fecha de la barra siguiente.
    is_session_close_bar = df.index.hour >= _CLOSE_HOUR
    is_session_close_bar = pd.Series(is_session_close_bar, index=df.index)

    return session_open_price, is_session_open_bar, is_session_close_bar


def indicators(df, sma_period, ret_threshold):
    close = df["close"]

    session_open_price, is_open_bar, is_close_bar = _session_building_blocks(df)

    # Retorno de la sesión diurna calculado en cada barra con datos vistos
    # hasta esa barra (close/open de la propia sesión); es económicamente
    # relevante en la barra de cierre, pero el cálculo nunca mira adelante.
    day_session_return = close / session_open_price - 1.0

    sma = close.rolling(window=sma_period, min_periods=sma_period).mean()

    out = pd.DataFrame(index=df.index)
    out["session_open_price"] = session_open_price
    out["day_session_return"] = day_session_return
    out["sma"] = sma
    out["close_minus_sma"] = close - sma
    out["is_session_open_bar"] = is_open_bar.astype(bool)
    out["is_session_close_bar"] = is_close_bar.astype(bool)
    out["ret_threshold_gap"] = ret_threshold - day_session_return
    return out


def generate_signals(df, sma_period, ret_threshold):
    ind = indicators(df, sma_period, ret_threshold)

    close = df["close"]
    is_close_bar = ind["is_session_close_bar"]

    sold_session = ind["day_session_return"] < ret_threshold          # (a)
    bull_regime = close > ind["sma"]                                  # (b)

    entries = (is_close_bar & sold_session & bull_regime).fillna(False)

    # Salida: cierre de la barra siguiente a la entrada, que -al entrar
    # únicamente en la última barra de la sesión de contado- es la primera
    # barra de la sesión siguiente (hold de una barra tras la reapertura).
    # shift(1) mira solo hacia atrás: exits[t] = entries[t-1], información
    # ya conocida en t -> causal. Si no aparece más dato (fin de la serie o
    # hueco), no hay barra siguiente y la posición simplemente no se marca
    # cerrada por esta regla (gestión de cierre de serie la resuelve el motor
    # de backtest, no la señal).
    exits = entries.shift(1, fill_value=False).astype(bool)

    entries = entries.astype(bool)

    return entries, exits