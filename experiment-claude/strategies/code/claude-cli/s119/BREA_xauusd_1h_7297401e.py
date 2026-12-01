import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Continuación de la primera hora de Londres en XAUUSD tras acumulación
# asiática estrecha en 1h.
#
# Constantes institucionales (no son parámetros libres porque son hechos de
# calendario/estructura de mercado, no valores a optimizar):
#   - REF_HOUR = 7   -> la barra 1h que abre a las 07:00 UTC cierra a las
#                       08:00 UTC, que es la apertura de Londres. Esa barra
#                       es la "barra de referencia" que cierra la ventana
#                       asiática.
#   - LONDON_TRIGGER_START = 8 -> primera hora de Londres (08:00-09:00 UTC).
#   - MAX_HOLD = 12  -> tope de barras en la operación para que no sobreviva
#                       a la siguiente sesión asiática (idea explícita).
#   - ATR_SQUEEZE_N = 100 y ATR_STOP_N = 14 -> periodos de ATR fijados por
#                       el propio razonamiento de la idea, no son parámetros
#                       libres a optimizar.
# ---------------------------------------------------------------------------

REF_HOUR = 7
LONDON_TRIGGER_START = 8
MAX_HOLD = 12
ATR_SQUEEZE_N = 100
ATR_STOP_N = 14

PARAM_SPACE = {
    "asia_n": (4, 14, "int"),
    "squeeze_k": (0.3, 2.0, "float"),
    "trigger_n": (1, 6, "int"),
    "trend_n": (20, 200, "int"),
    "stop_atr": (0.5, 4.0, "float"),
}


def _atr(df, n):
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


def indicators(df, asia_n, squeeze_k, trigger_n, trend_n, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    hour = df.index.hour

    is_ref_bar = pd.Series(hour == REF_HOUR, index=df.index)

    # Rango asiático: máximo/mínimo de las 'asia_n' barras que terminan en la
    # barra de referencia (solo datos pasados/actuales, sin lookahead).
    rolling_asia_high = high.rolling(asia_n, min_periods=asia_n).max()
    rolling_asia_low = low.rolling(asia_n, min_periods=asia_n).min()

    atr_squeeze = _atr(df, ATR_SQUEEZE_N)
    atr_stop = _atr(df, ATR_STOP_N)

    # Se fija el snapshot de la ventana asiática y del ATR de contracción en
    # la barra de referencia y se propaga hacia adelante (ffill: solo usa
    # información ya conocida, nunca futura) durante el resto de la sesión
    # de Londres, hasta que la siguiente barra de referencia lo reemplace.
    asian_high = rolling_asia_high.where(is_ref_bar).ffill()
    asian_low = rolling_asia_low.where(is_ref_bar).ffill()
    atr_squeeze_ref = atr_squeeze.where(is_ref_bar).ffill()

    asian_range = asian_high - asian_low
    squeeze_ratio = asian_range / atr_squeeze_ref

    sma_trend = close.rolling(trend_n, min_periods=trend_n).mean()

    out = pd.DataFrame(index=df.index)
    out["asian_high"] = asian_high
    out["asian_low"] = asian_low
    out["asian_range"] = asian_range
    out["atr_squeeze_ref"] = atr_squeeze_ref
    out["squeeze_ratio"] = squeeze_ratio
    out["atr_stop"] = atr_stop
    out["sma_trend"] = sma_trend
    out["is_ref_bar"] = is_ref_bar.astype(float)
    return out


def generate_signals(df, asia_n, squeeze_k, trigger_n, trend_n, stop_atr):
    close = df["close"]
    hour = df.index.hour

    ind = indicators(df, asia_n, squeeze_k, trigger_n, trend_n, stop_atr)

    squeeze_ok = ind["squeeze_ratio"] < squeeze_k
    trend_ok = close > ind["sma_trend"]

    london_hours = list(range(LONDON_TRIGGER_START, LONDON_TRIGGER_START + trigger_n))
    in_trigger_window = pd.Series(np.isin(hour, london_hours), index=df.index)

    breakout = close > ind["asian_high"]

    entries = (in_trigger_window & breakout & squeeze_ok & trend_ok).fillna(False)

    # --- Salidas -------------------------------------------------------
    entries_int = entries.astype(int)
    entry_id = entries_int.cumsum()
    bars_since_entry = entries.groupby(entry_id).cumcount()
    has_had_entry = entry_id > 0

    time_exit = (bars_since_entry >= MAX_HOLD) & has_had_entry

    structural_stop = (close < ind["asian_low"]) & has_had_entry

    entry_price = close.where(entries).ffill()
    atr_stop_level = entry_price - stop_atr * ind["atr_stop"]
    atr_stop_exit = (close < atr_stop_level) & has_had_entry

    exits = (time_exit | structural_stop | atr_stop_exit).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits