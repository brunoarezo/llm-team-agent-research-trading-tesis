import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "umbral_atr": (0.1, 2.5, "float"),
    "n_tendencia": (5, 30, "int"),
    "k_vol": (1.0, 3.0, "float"),
    "n_vol": (5, 40, "int"),
}

# Horas fijas del régimen horario de la estrategia (no son parámetros libres:
# definen la estructura temporal de la tesis, no el timing de la señal).
_HORA_REF = 21      # cierre europeo de referencia (fin de sesión Londres/NY)
_HORA_SESION_INI = 8   # inicio de la sesión Londres/NY que se mide para volatilidad
_HORA_ENTRADA = 2   # ventana asiática de entrada
_HORA_SALIDA = 8    # salida en la apertura/fijación de Londres
_HOLD_MAX = 12       # barras máximas de espera antes de forzar salida


def _true_range(df):
    prev_close = df["close"].shift(1)
    a = df["high"] - df["low"]
    b = (df["high"] - prev_close).abs()
    c = (df["low"] - prev_close).abs()
    return pd.concat([a, b, c], axis=1).max(axis=1)


def _ref_close_series(df):
    """Cierre de la barra hora_ref, propagado hacia adelante (causal)."""
    hours = df.index.hour
    ref_only = df["close"].where(hours == _HORA_REF)
    ref_filled = ref_only.ffill()
    return ref_only, ref_filled


def _session_range_series(df):
    """Rango high-low de la sesión 08:00-21:00 UTC, consolidado al cierre
    de la barra hora_ref y propagado hacia adelante (causal)."""
    hours = df.index.hour
    session_mask = (hours >= _HORA_SESION_INI) & (hours < _HORA_REF)
    day_key = df.index.normalize()

    high_masked = df["high"].where(session_mask)
    low_masked = df["low"].where(session_mask)

    # acumulados intradía dentro de cada día -> causales (solo usan barras
    # ya cerradas del propio día en curso)
    high_cum = high_masked.groupby(day_key).cummax()
    low_cum = low_masked.groupby(day_key).cummin()

    range_cum = high_cum - low_cum
    # el valor "definitivo" del día solo se toma cuando la sesión terminó
    range_at_close = range_cum.where(hours == _HORA_REF)
    range_filled = range_at_close.ffill()
    return range_at_close, range_filled


def indicators(df, atr_n, umbral_atr, n_tendencia, k_vol, n_vol):
    idx = df.index
    close = df["close"]

    tr = _true_range(df)
    atr = tr.rolling(atr_n, min_periods=1).mean()

    ref_only, C_prev = _ref_close_series(df)

    # tendencia: media de los cierres diarios de referencia
    ref_daily = ref_only.dropna()
    sma_tendencia_daily = ref_daily.rolling(n_tendencia, min_periods=n_tendencia).mean()
    sma_tendencia = sma_tendencia_daily.reindex(idx).ffill()

    # volatilidad: rango de la sesión previa vs media de las últimas n_vol sesiones
    range_at_close, range_prev = _session_range_series(df)
    range_daily = range_at_close.dropna()
    avg_range_daily = range_daily.rolling(n_vol, min_periods=n_vol).mean()
    avg_range_prev = avg_range_daily.reindex(idx).ffill()

    descuento_atr = (C_prev - close) / atr.replace(0, np.nan)

    out = pd.DataFrame(index=idx)
    out["atr"] = atr
    out["C_prev"] = C_prev
    out["descuento_atr"] = descuento_atr
    out["sma_tendencia"] = sma_tendencia
    out["range_prev"] = range_prev
    out["avg_range_prev"] = avg_range_prev
    out["umbral_atr_val"] = umbral_atr
    out["k_vol_val"] = k_vol
    return out


def generate_signals(df, atr_n, umbral_atr, n_tendencia, k_vol, n_vol):
    ind = indicators(df, atr_n, umbral_atr, n_tendencia, k_vol, n_vol)

    hours = df.index.hour

    cond_descuento = ind["descuento_atr"] >= umbral_atr
    cond_tendencia = ind["C_prev"] > ind["sma_tendencia"]
    cond_vol = ind["range_prev"] <= (k_vol * ind["avg_range_prev"])

    conditions_met = (
        (hours == _HORA_ENTRADA)
        & cond_descuento.fillna(False)
        & cond_tendencia.fillna(False)
        & cond_vol.fillna(False)
    ).to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        h = hours[i]
        if not in_position:
            if conditions_met[i]:
                entries[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            if h == _HORA_SALIDA:
                exits[i] = True
                in_position = False
            elif bars_held >= _HOLD_MAX:
                exits[i] = True
                in_position = False

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits