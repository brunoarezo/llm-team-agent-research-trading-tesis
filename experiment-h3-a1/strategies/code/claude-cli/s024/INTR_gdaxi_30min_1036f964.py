import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_period": (10, 30, "int"),
    "sma_period": (20, 60, "int"),
    "h_bars": (4, 16, "int"),
    "q": (0.1, 1.5, "float"),
    "s": (0.3, 2.5, "float"),
}

# Número de barras de 30 min en una sesión europea completa tipo Xetra
# (09:00-17:30 CET => 09:00, 09:30, ..., 17:00 = 17 barras). Es una constante
# de calendario fija (no se calcula a partir de los datos), por lo que no
# introduce información futura: simplemente codifica cuántas barras tiene
# como máximo un día de negociación.
_SESSION_BARS = 17


def _session_id(df):
    # Fecha de la propia barra (dato disponible en el momento de la barra,
    # no requiere ver barras futuras).
    return df.index.normalize()


def _true_range(df):
    prev_close = df["close"].shift(1)  # dato pasado, no futuro
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, atr_period, sma_period, h_bars, q, s):
    session = _session_id(df)

    atr = _true_range(df).rolling(atr_period, min_periods=atr_period).mean()
    sma = df["close"].rolling(sma_period, min_periods=sma_period).mean()

    # Apertura del día y nº de barra dentro del día: ambos son causales.
    # transform("first") toma el valor de la PRIMERA barra del día, que para
    # cualquier barra del mismo día es siempre una barra anterior o igual a
    # la actual (los datos están ordenados cronológicamente), nunca futura.
    day_open = df.groupby(session)["open"].transform("first")
    day_bar_idx = df.groupby(session).cumcount()

    day_gain = df["close"] - day_open

    entry_bar = day_bar_idx == h_bars
    entry_signal = entry_bar & (day_gain > q * atr) & (df["close"] > sma)

    # Nivel de stop: se fija SOLO en la barra de entrada (mínimo de esa barra
    # menos s*ATR) y se propaga hacia adelante dentro del mismo día con
    # ffill, que solo usa el último valor conocido en el PASADO, nunca uno
    # futuro.
    stop_raw = pd.Series(np.nan, index=df.index)
    stop_raw[entry_signal] = df.loc[entry_signal, "low"] - s * atr[entry_signal]
    stop_level = stop_raw.groupby(session).ffill()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["sma"] = sma
    out["day_open"] = day_open
    out["day_gain"] = day_gain
    out["day_bar_idx"] = day_bar_idx.astype(float)
    out["stop_level"] = stop_level
    return out


def generate_signals(df, atr_period, sma_period, h_bars, q, s):
    ind = indicators(df, atr_period, sma_period, h_bars, q, s)

    entries = (
        (ind["day_bar_idx"] == h_bars)
        & (ind["day_gain"] > q * ind["atr"])
        & (df["close"] > ind["sma"])
    )

    # Cierre forzado por nº de barra dentro del día (constante fija de
    # calendario, no derivada de datos futuros) y stop de riesgo, que solo
    # se activa una vez que existe un stop_level propagado desde una entrada
    # previa del mismo día (dato del pasado).
    forced_exit = ind["day_bar_idx"] >= (_SESSION_BARS - 1)
    stop_hit = ind["stop_level"].notna() & (df["low"] <= ind["stop_level"])

    exits = forced_exit | stop_hit

    entries = entries.fillna(False)
    exits = exits.fillna(False)
    return entries, exits