import pandas as pd
import numpy as np

# Constantes fijas de diseño (no son parámetros libres: no se optimizan ni
# generan inestabilidad de frontera). Sirven solo para separar sesiones y
# fijar la distancia del stop en múltiplos de ATR.
_GAP_THRESH_HOURS = 6.0   # una brecha temporal mayor a esto = cambio de sesion/dia
_STOP_ATR_MULT = 2.0      # distancia fija del stop, en ATR

PARAM_SPACE = {
    "calma_max": (0.3, 2.5, "float"),
    "ret_min": (-0.05, 0.02, "float"),
    "tic_max": (0.5, 3.0, "float"),
    "atr_n": (5, 30, "int"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, calma_max, ret_min, tic_max, atr_n, hold_bars):
    """
    Valores continuos, todos calculados exclusivamente con informacion de la
    barra actual y anteriores (rolling/diff/shift por defecto son hacia
    atras; groupby(...).transform('first') solo mira la primera barra de
    cada sesion, que por construccion siempre es <= la barra actual).
    """
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    prev_close = close.shift(1)
    true_range = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = true_range.rolling(window=atr_n, min_periods=atr_n).mean()

    bar_range = high - low
    calma_ratio = bar_range / atr.replace(0.0, np.nan)

    vol_avg = volume.rolling(window=atr_n, min_periods=atr_n).mean()
    vol_ratio = volume / vol_avg.replace(0.0, np.nan)

    # Hueco horario respecto de la barra INMEDIATAMENTE anterior (diff()
    # es hacia atras: gap_hours[i] usa index[i] e index[i-1], nunca index[i+1]).
    gap_hours = df.index.to_series().diff().dt.total_seconds() / 3600.0
    gap_hours = gap_hours.fillna(0.0)

    # Inicio de sesion detectado de forma causal: solo compara la barra
    # actual con la anterior, nunca con la siguiente.
    is_session_start = (gap_hours > _GAP_THRESH_HOURS)

    # session_id es una cuenta acumulada (cumsum), por lo que solo depende
    # de barras <= la actual.
    session_id = is_session_start.cumsum()

    # 'first' del grupo siempre corresponde a una barra <= la barra actual
    # (la primera barra de una sesion nunca puede estar en el futuro
    # respecto de otra barra de esa misma sesion), asi que esto no usa
    # informacion futura.
    session_first_close = close.groupby(session_id).transform("first")
    ret_session_so_far = close / session_first_close - 1.0

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["bar_range"] = bar_range
    out["calma_ratio"] = calma_ratio
    out["vol_avg"] = vol_avg
    out["vol_ratio"] = vol_ratio
    out["gap_hours"] = gap_hours
    out["session_id"] = session_id.astype(float)
    out["ret_session_so_far"] = ret_session_so_far
    out["is_session_start"] = is_session_start.astype(float)
    return out


def generate_signals(df, calma_max, ret_min, tic_max, atr_n, hold_bars):
    ind = indicators(df, calma_max, ret_min, tic_max, atr_n, hold_bars)

    is_session_start = ind["is_session_start"].astype(bool)

    # La barra que "acaba de cerrar" la sesion previa es siempre la
    # inmediatamente anterior a la primera barra de la nueva sesion. En
    # el momento en que esa barra cerro, todavia no se sabia que iba a
    # preceder al hueco (eso solo se confirma al ver la siguiente barra),
    # asi que la entrada solo puede ejecutarse, de forma causal, en el
    # cierre de la primera barra de la sesion nueva -- usando, via
    # shift(1) (estrictamente hacia atras), las condiciones de calma,
    # retorno y volumen de la barra que acaba de cerrar la sesion anterior.
    calma_prev = ind["calma_ratio"].shift(1)
    ret_prev_session = ind["ret_session_so_far"].shift(1)
    vol_ratio_prev = ind["vol_ratio"].shift(1)

    entries = (
        is_session_start
        & (calma_prev < calma_max)
        & (ret_prev_session > ret_min)
        & (vol_ratio_prev < tic_max)
    )
    entries = entries.fillna(False).astype(bool)

    # Salida por tiempo: hold_bars barras despues de la entrada. shift con
    # periodo positivo solo mira hacia atras (exit_time[i] = entries[i-hold_bars]).
    exit_time = entries.shift(hold_bars, fill_value=False)

    # Salida adicional por stop: se sigue el ultimo precio y ATR de entrada
    # con ffill (propaga hacia adelante un valor ya conocido del pasado,
    # nunca del futuro).
    entry_price = df["close"].where(entries).ffill()
    entry_atr = ind["atr"].where(entries).ffill()
    stop_hit = df["close"] < (entry_price - _STOP_ATR_MULT * entry_atr)
    stop_hit = stop_hit.fillna(False)

    exits = (exit_time | stop_hit).fillna(False).astype(bool)

    return entries, exits