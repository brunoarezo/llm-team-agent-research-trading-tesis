import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_gap": (0.5, 3.0, "float"),      # umbral en múltiplos de sigma del hueco
    "gap_win": (10, 60, "int"),        # nº de días pasados para estimar la sigma del hueco
    "exit_min": (540, 840, "int"),     # minuto del día (GMT) límite de salida, p.ej. 690 = 11:30
}


def _session_columns(df):
    """Columnas auxiliares derivadas puramente del índice/barra actual (sin fugas)."""
    hour = df.index.hour
    minute = df.index.minute
    minutes_of_day = hour * 60 + minute

    is_open_bar = (hour == 7) & (minute == 0)     # primera barra de efectivo (07:00 GMT)
    is_close_bar = (hour == 16) & (minute == 30)   # cierre de la sesión de efectivo (16:30 GMT)

    return minutes_of_day, is_open_bar, is_close_bar


def indicators(df, k_gap, gap_win, exit_min):
    minutes_of_day, is_open_bar, is_close_bar = _session_columns(df)

    # Cierre de sesión (16:30) propagado hacia adelante: en cada instante representa
    # el último cierre de efectivo YA CONOCIDO (solo mira hacia atrás).
    session_close = df["close"].where(is_close_bar)
    prev_close = session_close.ffill()

    # Hueco = retorno entre el cierre de efectivo previo (ffill, pasado) y la apertura actual.
    gap = df["open"] / prev_close - 1.0

    # Serie diaria del hueco, tomada SOLO en las barras de apertura (una por día,
    # en orden cronológico). Se usa para estimar la sigma sin usar el propio día.
    open_gap = gap.where(is_open_bar)
    daily_gap = open_gap.dropna()

    min_p = max(5, gap_win // 2)
    daily_gap_std = daily_gap.rolling(window=gap_win, min_periods=min_p).std()

    # Clave anti-fuga: se desplaza un día HACIA ADELANTE en el tiempo (shift(1) sobre
    # la serie diaria), de modo que la sigma usada para juzgar el hueco del día D
    # se calculó exclusivamente con huecos de días ANTERIORES a D, nunca con el de D.
    daily_gap_std_lagged = daily_gap_std.shift(1)

    # Se reexpande a la rejilla de 15min propagando hacia adelante (ffill = solo pasado).
    gap_std = daily_gap_std_lagged.reindex(df.index).ffill()
    gap_std = gap_std.fillna(np.inf)  # sin histórico suficiente -> nunca dispara

    gap_threshold = k_gap * gap_std
    gap_z = gap / gap_std.replace(0.0, np.inf)

    # Retorno de la propia barra de apertura (close vs open de esa misma barra):
    # mide si la barra ha seguido extendiendo el hueco a la baja.
    open_bar_return = (df["close"] / df["open"] - 1.0).where(is_open_bar)

    out = pd.DataFrame(index=df.index)
    out["gap"] = gap
    out["gap_std"] = gap_std
    out["gap_threshold"] = gap_threshold
    out["gap_z"] = gap_z
    out["prev_close"] = prev_close
    out["open_bar_return"] = open_bar_return
    out["minutes_of_day"] = minutes_of_day
    out["is_open_bar"] = is_open_bar.astype(int)
    out["is_close_bar"] = is_close_bar.astype(int)

    return out


def generate_signals(df, k_gap, gap_win, exit_min):
    ind = indicators(df, k_gap, gap_win, exit_min)

    minutes_of_day = ind["minutes_of_day"]
    is_open_bar = ind["is_open_bar"].astype(bool)

    gap = ind["gap"]
    gap_threshold = ind["gap_threshold"]
    prev_close = ind["prev_close"]

    # Entrada: en la barra de apertura (07:00 GMT), hueco negativo y de magnitud
    # superior a k_gap * sigma (estimada solo con días pasados), y la propia barra
    # de apertura no ha seguido extendiendo el hueco a la baja (close > open).
    gap_is_negative = gap < 0
    gap_is_significant = gap.abs() > gap_threshold
    not_extending = df["close"] > df["open"]

    entries = is_open_bar & gap_is_negative & gap_is_significant & not_extending
    entries = entries.fillna(False).astype(bool)

    # Salida: relleno completo del hueco (close >= cierre del día anterior) o
    # llegada al minuto límite exit_min, lo que ocurra antes. Al ser exit_min
    # anterior al fin de sesión, nunca se mantiene la posición fuera de la sesión.
    gap_filled = df["close"] >= prev_close
    time_exit = minutes_of_day >= exit_min

    exits = gap_filled | time_exit
    exits = exits.fillna(False).astype(bool)

    return entries, exits