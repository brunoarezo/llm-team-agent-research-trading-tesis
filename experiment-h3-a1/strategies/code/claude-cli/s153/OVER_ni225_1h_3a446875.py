import numpy as np
import pandas as pd

PARAM_SPACE = {
    "range_n": (3, 20, "int"),        # ventana corta para el rango verdadero medio (contracción)
    "atr_base_n": (50, 150, "int"),   # ventana larga de referencia para el rango verdadero medio
    "range_mult": (0.3, 1.0, "float"),# umbral de contracción: short_atr < range_mult * long_atr
    "trend_n": (5, 50, "int"),        # ventana de la media móvil de tendencia
    "hold_bars": (2, 30, "int"),      # máximo de barras a mantener la posición desde la entrada
}

# Horas fijas de la sesión de contado de Tokio (TSE), asumiendo timestamps en hora local
# de Japón etiquetados en la apertura de la barra: la barra 14:00-15:00 es la última barra
# completa de la sesión (cierre a las 15:00) y la barra 09:00-10:00 es la primera de la sesión.
_SESSION_LAST_BAR_HOUR = 14
_SESSION_FIRST_BAR_HOUR = 9


def indicators(df, range_n, atr_base_n, range_mult, trend_n, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prev_close = close.shift(1)  # solo pasado

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    short_atr = tr.rolling(range_n).mean()
    long_atr = tr.rolling(atr_base_n).mean()
    atr_ratio = short_atr / long_atr

    ma_trend = close.rolling(trend_n).mean()
    dist_to_trend = close - ma_trend

    is_session_close = pd.Series(
        df.index.hour == _SESSION_LAST_BAR_HOUR, index=df.index
    )
    is_session_open = pd.Series(
        df.index.hour == _SESSION_FIRST_BAR_HOUR, index=df.index
    )

    out = pd.DataFrame(
        {
            "tr": tr,
            "short_atr": short_atr,
            "long_atr": long_atr,
            "atr_ratio": atr_ratio,
            "ma_trend": ma_trend,
            "dist_to_trend": dist_to_trend,
            "is_session_close": is_session_close,
            "is_session_open": is_session_open,
        },
        index=df.index,
    )
    return out


def generate_signals(df, range_n, atr_base_n, range_mult, trend_n, hold_bars):
    ind = indicators(df, range_n, atr_base_n, range_mult, trend_n, hold_bars)
    close = df["close"]
    n = len(df)

    contraction = (ind["atr_ratio"] < range_mult).fillna(False)
    above_trend = (close > ind["ma_trend"]).fillna(False)
    is_session_close = ind["is_session_close"].fillna(False).to_numpy()
    is_session_open = ind["is_session_open"].fillna(False).to_numpy()

    entries_bool = (is_session_close & contraction.to_numpy() & above_trend.to_numpy())

    # Para cada posición i, primera posición j > i cuya barra sea apertura de sesión
    # (marcador puramente calendario/hora, no usa precios futuros).
    open_positions = np.flatnonzero(is_session_open)
    all_pos = np.arange(n)
    if len(open_positions) > 0:
        insert_pos = np.searchsorted(open_positions, all_pos, side="right")
        has_next_open = insert_pos < len(open_positions)
        next_open_pos = np.where(
            has_next_open,
            open_positions[np.minimum(insert_pos, len(open_positions) - 1)],
            n - 1,
        )
    else:
        next_open_pos = np.full(n, n - 1, dtype=int)

    hold_target_pos = np.minimum(all_pos + hold_bars, n - 1)
    exit_target_pos = np.minimum(next_open_pos, hold_target_pos)

    exits_arr = np.zeros(n, dtype=bool)
    entry_idx = np.flatnonzero(entries_bool)
    if len(entry_idx) > 0:
        exits_arr[exit_target_pos[entry_idx]] = True

    entries = pd.Series(entries_bool, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits