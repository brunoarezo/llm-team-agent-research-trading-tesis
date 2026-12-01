import pandas as pd
import numpy as np

PARAM_SPACE = {
    "gap_horas": (0.5, 10.0, "float"),   # horas mínimas de salto temporal para considerar "nueva sesión" (rollover diario o fin de semana)
    "gap_min": (0.2, 3.0, "float"),      # tamaño mínimo del hueco bajista, en múltiplos de ATR
    "atr_n": (5, 30, "int"),             # nº de barras para el ATR de referencia
    "hold_max": (5, 200, "int"),         # barras máximas en posición antes de salir por tiempo
}


def _atr(df, atr_n):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(atr_n, min_periods=atr_n).mean()


def indicators(df, gap_horas, gap_min, atr_n, hold_max):
    atr = _atr(df, atr_n)
    # ATR conocido ANTES de la barra actual, para no filtrar información
    # de la propia barra que dispara la entrada.
    atr_prev = atr.shift(1)

    # Horas transcurridas desde la barra anterior (causal: usa timestamps
    # ya conocidos en el momento de la barra actual).
    hours_since_prev = (
        df.index.to_series().diff().dt.total_seconds() / 3600.0
    )

    prev_close = df["close"].shift(1)
    gap_size = prev_close - df["open"]          # positivo = hueco bajista
    gap_threshold = gap_min * atr_prev
    bullish_strength = df["close"] - df["open"]  # positivo = barra alcista

    out = pd.DataFrame(
        {
            "atr_prev": atr_prev,
            "hours_since_prev": hours_since_prev,
            "gap_size": gap_size,
            "gap_threshold": gap_threshold,
            "bullish_strength": bullish_strength,
        },
        index=df.index,
    )
    return out


def generate_signals(df, gap_horas, gap_min, atr_n, hold_max):
    ind = indicators(df, gap_horas, gap_min, atr_n, hold_max)

    new_session = ind["hours_since_prev"] > gap_horas
    gap_down_enough = ind["gap_size"] > ind["gap_threshold"]
    absorbed = ind["bullish_strength"] > 0

    entry_condition = (new_session & gap_down_enough & absorbed).fillna(False)

    prev_close = df["close"].shift(1)  # nivel de cierre previo al hueco

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].values
    entry_cond = entry_condition.values
    target = prev_close.values

    in_position = False
    entry_idx = -1
    target_level = np.nan

    for i in range(1, n):
        if not in_position:
            if entry_cond[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                target_level = target[i]
        else:
            bars_held = i - entry_idx
            if close[i] >= target_level or bars_held >= hold_max:
                exits.iloc[i] = True
                in_position = False

    return entries, exits