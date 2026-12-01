import pandas as pd
import numpy as np

PARAM_SPACE = {
    "win_bars": (1, 6, "int"),      # tamaño de la ventana de cierre (barras de 30min antes del cierre, excluyendo la barra final)
    "k_tic": (1.0, 3.0, "float"),   # umbral de actividad: volumen / promedio de volumen en la misma hora
    "vol_n": (5, 30, "int"),        # nº de sesiones previas usadas para el promedio de volumen por hora del día
    "hold_bars": (1, 10, "int"),    # nº máximo de barras en posición tras la entrada
}


def _rank_from_end(index):
    """
    Para cada barra devuelve cuántos "slots" horarios distintos hay desde ella
    hasta el último slot horario observado en todo el histórico (0 = último
    slot del día, 1 = penúltimo, ...). Esto es información de calendario de
    mercado (a qué hora cierra la sesión), no información de precio/volumen
    futuro: un operador conoce de antemano el horario de cierre del mercado.
    """
    times = index.time
    unique_times = sorted(set(times))
    order = {t: i for i, t in enumerate(unique_times)}
    n_times = len(unique_times)
    rank = np.array([n_times - 1 - order[t] for t in times], dtype=float)
    return rank


def indicators(df, win_bars, k_tic, vol_n, hold_bars):
    idx = df.index
    rank_from_end = _rank_from_end(idx)
    time_keys = pd.Index(idx.time)

    # Promedio de volumen en la MISMA hora del día, sobre las vol_n sesiones
    # anteriores (shift(1) excluye la barra actual, evitando fuga de datos).
    min_p = max(3, vol_n // 3)
    avg_vol_hour = (
        df["volume"]
        .groupby(time_keys)
        .transform(lambda s: s.shift(1).rolling(window=vol_n, min_periods=min_p).mean())
    )

    vol_ratio = df["volume"] / avg_vol_hour.replace(0, np.nan)

    bullish = df["close"] - df["open"]

    prev3_max_close = df["close"].shift(1).rolling(window=3, min_periods=3).max()
    breakout = df["close"] - prev3_max_close

    # Ventana de cierre: barras dentro de las últimas win_bars antes del
    # cierre, EXCLUYENDO la barra final de la sesión (rank 0), para que
    # siempre exista una barra siguiente dentro de la misma sesión donde
    # ejecutar la entrada.
    in_window = ((rank_from_end >= 1) & (rank_from_end <= win_bars)).astype(float)
    is_session_close = (rank_from_end == 0).astype(float)

    out = pd.DataFrame(
        {
            "rank_from_end": rank_from_end,
            "in_window": in_window,
            "is_session_close": is_session_close,
            "avg_vol_hour": avg_vol_hour,
            "vol_ratio": vol_ratio,
            "bullish": bullish,
            "breakout": breakout,
        },
        index=df.index,
    )
    return out


def generate_signals(df, win_bars, k_tic, vol_n, hold_bars):
    ind = indicators(df, win_bars, k_tic, vol_n, hold_bars)

    condition = (
        (ind["in_window"] > 0)
        & (ind["vol_ratio"] > k_tic)
        & (ind["bullish"] > 0)
        & (ind["breakout"] > 0)
    ).fillna(False)

    # La condición se evalúa sobre la última barra CERRADA dentro de la
    # ventana; la entrada ocurre en la apertura de la barra siguiente.
    entries = condition.shift(1).fillna(False).astype(bool)

    # Salida: última barra de la sesión (cierre del día) o hold_bars barras
    # después de la entrada, lo que ocurra primero.
    is_close = ind["is_session_close"] > 0
    hold_exit = entries.shift(hold_bars).fillna(False).astype(bool)
    exits = (is_close | hold_exit).astype(bool)

    entries = entries.reindex(df.index).fillna(False).astype(bool)
    exits = exits.reindex(df.index).fillna(False).astype(bool)

    return entries, exits