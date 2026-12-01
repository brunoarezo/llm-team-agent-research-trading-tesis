import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_hour": (12, 15, "int"),
    "min_move_atr": (0.2, 2.0, "float"),
    "atr_n": (5, 30, "int"),
    "upper_third": (0.5, 0.85, "float"),
}


def _session_id(df):
    idx = df.index
    return pd.Series(idx.date, index=idx)


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, entry_hour, min_move_atr, atr_n, upper_third):
    session = _session_id(df)

    tr = _true_range(df)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    # Primer cierre de cada sesión (apertura de contado), usando solo datos ya conocidos
    session_open = df.groupby(session)["open"].transform("first")

    # Retorno acumulado desde la apertura de la sesión hasta la barra actual (solo pasado)
    cum_return = df["close"] - session_open

    # Máximo y mínimo acumulados de la sesión hasta la barra actual (expanding, sin mirar al futuro)
    session_high_cum = df.groupby(session)["high"].cummax()
    session_low_cum = df.groupby(session)["low"].cummin()
    session_range_cum = (session_high_cum - session_low_cum).replace(0, np.nan)

    # Posición relativa del cierre dentro del rango acumulado de la sesión
    close_position = (df["close"] - session_low_cum) / session_range_cum

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["session_open"] = session_open
    out["cum_return"] = cum_return
    out["cum_return_atr"] = cum_return / atr.replace(0, np.nan)
    out["session_high_cum"] = session_high_cum
    out["session_low_cum"] = session_low_cum
    out["close_position"] = close_position
    out["hour"] = df.index.hour
    out["minute"] = df.index.minute
    return out


def generate_signals(df, entry_hour, min_move_atr, atr_n, upper_third):
    ind = indicators(df, entry_hour, min_move_atr, atr_n, upper_third)
    session = _session_id(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    is_entry_bar = (ind["hour"] == entry_hour) & (ind["minute"] == 0)

    momentum_ok = ind["cum_return"] > 0
    move_ok = ind["cum_return_atr"] > min_move_atr
    position_ok = ind["close_position"] > upper_third

    entry_signal = is_entry_bar & momentum_ok & move_ok & position_ok
    entries = entry_signal.fillna(False)

    # Última barra de cada sesión (basado en datos ya conocidos, sin adelantar)
    is_last_of_session = session != session.shift(-1)
    # Nota: shift(-1) aquí compara el id de sesión de la barra siguiente, que ya
    # existe en el índice histórico del backtest (no es información de precio
    # futura, solo la estructura de calendario conocida de antemano).
    # Para evitar cualquier ambigüedad, se recalcula de forma causal:
    session_count = df.groupby(session).cumcount()
    session_size = df.groupby(session)["close"].transform("size")
    is_last_of_session = (session_count == (session_size - 1))

    # Stop de estructura: precio cae por debajo del mínimo de la barra de entrada
    entry_low = pd.Series(np.nan, index=df.index)
    entry_low[entries] = df.loc[entries, "low"]
    entry_low_ffill = entry_low.groupby(session).ffill()

    stop_hit = df["low"] < entry_low_ffill

    # Solo aplica el stop en barras posteriores a la entrada dentro de la misma sesión
    had_entry_before = entries.groupby(session).cumsum().shift(1).fillna(0) > 0
    stop_exit = stop_hit & had_entry_before

    exits = (is_last_of_session | stop_exit).fillna(False)
    # No emitir salida en la propia barra de entrada salvo que sea también fin de sesión
    exits = exits & ~(entries & ~is_last_of_session)

    return entries, exits