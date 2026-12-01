import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k": (0.5, 2.5, "float"),           # multiplicador de la desviacion tipica para el umbral de entrada
    "n_sessions": (15, 80, "int"),      # sesiones (dias) usadas para la desviacion tipica del retorno intradia
    "confirm_bars": (2, 8, "int"),      # barras previas usadas para confirmar que el empuje bajista sigue vivo
    "atr_window": (10, 48, "int"),      # ventana horaria del ATR usado en el stop adverso
    "atr_mult": (1.0, 4.0, "float"),    # multiplicador del ATR para el stop adverso
}


def _base_calcs(df, confirm_bars, atr_window):
    """Calculos comunes y causales reutilizados por indicators() y generate_signals()."""
    idx = df.index
    hour = idx.hour
    session_date = idx.normalize()

    # Apertura de la sesion de Tokio: primer 'open' disponible de cada dia natural.
    # transform('first') solo usa el primer valor cronologico del grupo -> no hay fuga futura.
    session_open = df["open"].groupby(session_date).transform("first")

    # Retorno acumulado desde la apertura de Tokio hasta la barra actual (solo pasado/presente).
    intraday_ret = df["close"] / session_open - 1.0

    # Valor representativo del "empuje" de cada sesion, tomado al final de la ventana (07:00 GMT).
    marker = intraday_ret.where(hour == 7)
    marker_daily = marker.groupby(session_date).transform(lambda s: s.sum(min_count=1))
    day_level = marker_daily.groupby(session_date).first()

    # Desviacion tipica movil de las ultimas n_sessions sesiones, desplazada un dia completo
    # para que el umbral del dia actual solo dependa de dias anteriores (nunca del dia en curso).
    min_periods = max(5, len(day_level) // 1000 + 1)  # placeholder, se sobreescribe abajo
    return idx, hour, session_date, session_open, intraday_ret, day_level, marker


def indicators(df, k, n_sessions, confirm_bars, atr_window, atr_mult):
    idx = df.index
    hour = idx.hour
    session_date = idx.normalize()

    session_open = df["open"].groupby(session_date).transform("first")
    intraday_ret = df["close"] / session_open - 1.0

    marker = intraday_ret.where(hour == 7)
    marker_daily = marker.groupby(session_date).transform(lambda s: s.sum(min_count=1))
    day_level = marker_daily.groupby(session_date).first()

    min_periods = max(5, n_sessions // 3)
    rolling_std_day = day_level.rolling(window=n_sessions, min_periods=min_periods).std()
    shifted_std_day = rolling_std_day.shift(1)  # excluye el dia en curso por completo

    threshold_std = pd.Series(session_date, index=df.index).map(shifted_std_day)

    # Minimo de las 'confirm_bars' barras previas (excluye la barra actual via shift(1)).
    prev_low_min = df["low"].rolling(window=confirm_bars, min_periods=confirm_bars).min().shift(1)

    # ATR causal sobre atr_window barras horarias.
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_window, min_periods=atr_window).mean()

    adverse_level = session_open - atr_mult * atr

    out = pd.DataFrame(index=df.index)
    out["session_open"] = session_open
    out["intraday_ret"] = intraday_ret
    out["threshold_std"] = threshold_std
    out["entry_threshold"] = -k * threshold_std
    out["prev_low_min"] = prev_low_min
    out["atr"] = atr
    out["adverse_level"] = adverse_level
    return out


def generate_signals(df, k, n_sessions, confirm_bars, atr_window, atr_mult):
    ind = indicators(df, k, n_sessions, confirm_bars, atr_window, atr_mult)
    idx = df.index
    hour = idx.hour

    in_entry_window = (hour >= 4) & (hour <= 7)

    entries = (
        in_entry_window
        & (ind["intraday_ret"] < ind["entry_threshold"])
        & (df["close"] < ind["prev_low_min"])
    )
    entries = entries.fillna(False).astype(bool)

    time_exit = hour == 14
    recovery_exit = df["close"] >= ind["session_open"]
    adverse_exit = df["close"] < ind["adverse_level"]

    session_window = (hour >= 4) & (hour <= 14)
    exits = time_exit | (session_window & (recovery_exit | adverse_exit))
    exits = exits.fillna(False).astype(bool)

    return entries, exits