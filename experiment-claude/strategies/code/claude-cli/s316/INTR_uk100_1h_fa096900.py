import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_hour": (1, 6, "int"),      # horas antes del cierre de sesión para el corte de "mañana"
    "weak_thr": (0.001, 0.02, "float"),   # umbral de debilidad de la mañana (retorno negativo)
    "crash_thr": (0.02, 0.10, "float"),   # umbral de exclusión por desplome real
    "stop_atr": (0.5, 3.0, "float"),      # múltiplo de ATR(14) para el stop
}


def _session_stats(df):
    """Calcula, de forma causal, estadísticos de la sesión acumulados
    barra a barra (nunca usa información posterior a la barra actual)."""
    date_key = df.index.normalize()

    day_open = df.groupby(date_key)["open"].transform("first")
    running_high = df.groupby(date_key)["high"].cummax()
    running_low = df.groupby(date_key)["low"].cummin()

    morning_return = df["close"] / day_open - 1.0
    morning_range = (running_high - running_low).replace(0.0, np.nan)
    close_position = (df["close"] - running_low) / morning_range

    # True Range / ATR(14) causal (solo usa cierre previo y barras pasadas)
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14).mean()

    # Hora de cierre de sesión: dato de calendario/estructura horaria (no precio),
    # se obtiene del propio índice temporal, no de valores futuros de precio.
    session_close_hour = int(df.index.hour.max())

    return date_key, day_open, running_high, running_low, morning_return, close_position, atr14, session_close_hour


def indicators(df, entry_hour, weak_thr, crash_thr, stop_atr):
    (date_key, day_open, running_high, running_low, morning_return,
     close_position, atr14, session_close_hour) = _session_stats(df)

    hour = df.index.hour
    entry_hour_of_day = session_close_hour - entry_hour
    is_entry_bar = hour == entry_hour_of_day
    is_close_bar = hour == session_close_hour

    # Valores de mañana "bloqueados" en la barra de entrada y propagados
    # solo hacia adelante dentro del mismo día (ffill causal, sin fuga entre días).
    morning_low_at_entry = running_low.where(is_entry_bar)
    morning_low_locked = morning_low_at_entry.groupby(date_key).ffill()

    atr_at_entry = atr14.where(is_entry_bar)
    atr_locked = atr_at_entry.groupby(date_key).ffill()

    stop_level = morning_low_locked - stop_atr * atr_locked

    out = pd.DataFrame(index=df.index)
    out["morning_return"] = morning_return
    out["close_position"] = close_position
    out["running_low"] = running_low
    out["running_high"] = running_high
    out["atr14"] = atr14
    out["stop_level"] = stop_level
    out["is_entry_bar"] = is_entry_bar.astype(int)
    out["is_close_bar"] = is_close_bar.astype(int)
    return out


def generate_signals(df, entry_hour, weak_thr, crash_thr, stop_atr):
    ind = indicators(df, entry_hour, weak_thr, crash_thr, stop_atr)

    is_entry_bar = ind["is_entry_bar"].astype(bool)
    is_close_bar = ind["is_close_bar"].astype(bool)
    morning_return = ind["morning_return"]
    close_position = ind["close_position"]
    stop_level = ind["stop_level"]

    entries = (
        is_entry_bar
        & (morning_return < -weak_thr)
        & (close_position <= 0.33)
        & (morning_return > -crash_thr)
    ).fillna(False)

    exit_stop = (df["close"] < stop_level).fillna(False)
    exits = (is_close_bar | exit_stop).fillna(False)

    entries = entries.reindex(df.index, fill_value=False)
    exits = exits.reindex(df.index, fill_value=False)

    return entries, exits