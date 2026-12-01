import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (10, 50, "int"),
    "g_lo": (0.10, 0.60, "float"),
    "g_hi": (0.40, 1.20, "float"),
}

# La sesion de aapl 2h tiene barras fijas en las horas 14, 16, 18, 20 y 22.
# La ultima barra de cada sesion es siempre la de hora 22: esto es una
# propiedad conocida de antemano de la rejilla horaria, no un dato futuro.
_SESSION_CLOSE_HOUR = 22


def _daily_building_blocks(df, n_atr):
    """Agregados diarios causales: para cada sesion D solo usa datos de D o
    anteriores, y los valores que dependen de 'la sesion ya cerrada' se
    desplazan (shift) antes de reutilizarse en la sesion siguiente."""
    session_date = df.index.normalize()

    daily_high = df["high"].groupby(session_date).max()
    daily_low = df["low"].groupby(session_date).min()
    daily_close = df["close"].groupby(session_date).last()

    prev_daily_close = daily_close.shift(1)  # cierre de la sesion anterior

    tr1 = daily_high - daily_low
    tr2 = (daily_high - prev_daily_close).abs()
    tr3 = (daily_low - prev_daily_close).abs()
    tr_daily = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr_daily = tr_daily.rolling(n_atr, min_periods=n_atr).mean()
    # atr_daily[D] solo puede conocerse una vez cerrada la sesion D (usa su
    # propio high/low). Se desplaza un dia para que la sesion D+1 disponga,
    # al abrir, del ATR calculado con sesiones estrictamente anteriores.
    atr_daily_lagged = atr_daily.shift(1)

    return session_date, prev_daily_close, atr_daily_lagged


def indicators(df, n_atr, g_lo, g_hi):
    session_date, prev_daily_close, atr_daily_lagged = _daily_building_blocks(df, n_atr)

    prev_session_close = session_date.map(prev_daily_close)
    atr = session_date.map(atr_daily_lagged)

    hour = pd.Series(df.index.hour, index=df.index)
    is_first_bar = (df.groupby(session_date).cumcount() == 0).astype(float)
    is_session_close_bar = (hour == _SESSION_CLOSE_HOUR).astype(float)

    gap = (df["open"] - prev_session_close) / atr

    out = pd.DataFrame(index=df.index)
    out["gap"] = gap
    out["atr_d"] = atr
    out["prev_session_close"] = prev_session_close
    out["is_first_bar"] = is_first_bar
    out["is_session_close_bar"] = is_session_close_bar
    return out


def generate_signals(df, n_atr, g_lo, g_hi):
    ind = indicators(df, n_atr, g_lo, g_hi)

    gap = ind["gap"]
    atr_ok = ind["atr_d"].notna() & (ind["atr_d"] > 0)
    is_first_bar = ind["is_first_bar"] == 1.0
    is_session_close_bar = ind["is_session_close_bar"] == 1.0
    prev_close = ind["prev_session_close"]

    gap_moderado_bajista = (gap >= -g_hi) & (gap <= -g_lo)

    entries = is_first_bar & atr_ok & gap.notna() & gap_moderado_bajista

    hueco_cerrado = prev_close.notna() & (df["close"] >= prev_close)
    exits = hueco_cerrado | is_session_close_bar

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits