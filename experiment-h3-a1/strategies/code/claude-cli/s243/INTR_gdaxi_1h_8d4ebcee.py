import pandas as pd
import numpy as np

PARAM_SPACE = {
    "us_drop": (0.3, 3.0, "float"),
    "stop_atr": (0.5, 4.0, "float"),
    "hold_max": (4, 16, "int"),
    "atr_period": (5, 30, "int"),
}

# Horas fijas (CET, hora local de Fráncfort) que definen la estructura de la
# sesión. No son parámetros libres porque no representan un umbral de riesgo
# ajustable sino el calendario institucional del mercado.
_FIRST_SESSION_HOUR = 9    # barra 09:00-10:00: primera barra de la sesión alemana
_SECOND_SESSION_HOUR = 10  # barra 10:00-11:00: segunda barra -> entrada
_CASH_CLOSE_HOUR = 17      # barra 17:00-18:00: proxy de cierre del contado (17:30)
_US_REF_HOUR = 21          # barra 21:00-22:00: proxy de referencia americana (22:00)


def indicators(df, us_drop, stop_atr, hold_max, atr_period):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = np.maximum(
        high - low,
        np.maximum((high - prev_close).abs(), (low - prev_close).abs()),
    )
    atr = tr.rolling(window=atr_period, min_periods=atr_period).mean()

    hour = df.index.hour
    date = df.index.normalize()
    date_s = pd.Series(date, index=df.index)

    is_first_bar = pd.Series(hour == _FIRST_SESSION_HOUR, index=df.index)
    is_cash_close_bar = pd.Series(hour == _CASH_CLOSE_HOUR, index=df.index)
    is_us_ref_bar = pd.Series(hour == _US_REF_HOUR, index=df.index)

    # Mínimo de la primera barra de la sesión, propagado hacia adelante SOLO
    # dentro del mismo día (ffill nunca usa datos futuros).
    session_first_low = low.where(is_first_bar)
    session_first_low = session_first_low.groupby(date_s).ffill()

    # Valores diarios (uno por día) del cierre "de contado" (~17:30) y del
    # cierre de referencia americana (~22:00), junto con el ATR en ese
    # instante, usados para medir la caída de la sesión americana previa.
    close_1730_daily = close.where(is_cash_close_bar).groupby(date_s).last()
    close_2200_daily = close.where(is_us_ref_bar).groupby(date_s).last()
    atr_1730_daily = atr.where(is_cash_close_bar).groupby(date_s).last()

    us_drop_price_daily = close_2200_daily - close_1730_daily
    us_drop_atr_daily = us_drop_price_daily / atr_1730_daily

    # Se desplaza un día de negociación hacia adelante: el día D solo puede
    # conocer la caída de la sesión americana del día D-1 (dato ya cerrado
    # y disponible antes de la apertura de D).
    us_drop_atr_prev = us_drop_atr_daily.shift(1)

    prev_session_us_drop_atr = date_s.map(us_drop_atr_prev)

    out = pd.DataFrame(
        {
            "atr": atr,
            "session_first_low": session_first_low,
            "prev_session_us_drop_atr": prev_session_us_drop_atr,
        },
        index=df.index,
    )
    return out


def generate_signals(df, us_drop, stop_atr, hold_max, atr_period):
    ind = indicators(df, us_drop, stop_atr, hold_max, atr_period)
    atr = ind["atr"]
    session_first_low = ind["session_first_low"]
    prev_drop_atr = ind["prev_session_us_drop_atr"]

    hour = df.index.hour
    is_second_bar = pd.Series(hour == _SECOND_SESSION_HOUR, index=df.index)
    is_cash_close_bar = pd.Series(hour == _CASH_CLOSE_HOUR, index=df.index)

    bearish_prev_session = (prev_drop_atr < -us_drop).fillna(False)
    no_new_low = (df["close"] > session_first_low).fillna(False)

    entries = is_second_bar & bearish_prev_session & no_new_low
    entries = entries.fillna(False).astype(bool)

    exit_cash_close = is_cash_close_bar.fillna(False)
    exit_stop = (df["close"] < (session_first_low - stop_atr * atr)).fillna(False)
    # hold_max barras después de cada entrada: se usa un desplazamiento
    # hacia adelante (shift positivo) sobre las propias entradas, que solo
    # emplea información pasada (causal, sin mirar al futuro).
    exit_hold = entries.shift(hold_max, fill_value=False)

    exits = (exit_cash_close | exit_stop | exit_hold).fillna(False).astype(bool)

    return entries, exits