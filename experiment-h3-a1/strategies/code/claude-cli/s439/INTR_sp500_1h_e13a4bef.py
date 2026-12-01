import numpy as np
import pandas as pd

# Asunciones de sesión (horas en la zona horaria propia del índice en los datos):
#   apertura de contado EE. UU.  -> hora 9  (bar 09:00-10:00, aprox. 9:30 ET)
#   cierre de contado EE. UU.    -> última barra de la sesión = hora 15 (bar 15:00-16:00,
#                                   que cierra a las 16:00 ET)
US_OPEN_HOUR = 9
US_LAST_SESSION_HOUR = 15

PARAM_SPACE = {
    "atr_len": (24, 150, "int"),
    "gap_atr": (0.2, 2.0, "float"),
    "target_atr": (0.2, 2.0, "float"),
    "stop_atr": (1.0, 4.5, "float"),
    "max_hold": (2, 10, "int"),
}


def _session_context(df, atr_len):
    """
    Un solo pase causal sobre el DataFrame que calcula:
      - atr_pct: ATR de atr_len barras normalizado por close (continuo, en todas las barras).
      - is_open_bar: True en la barra que abre la sesión de contado de EE. UU.
      - ret_noche: retorno log del tramo nocturno, definido SOLO en las barras de apertura
        (close de la barra anterior a la apertura / close de la última barra de la
        sesión de EE. UU. anterior), NaN en el resto.
    No usa ninguna información posterior a la barra actual: el cierre de sesión anterior
    se va acumulando barra a barra a medida que se recorre la serie en orden.
    """
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()
    atr_pct = atr / close

    hours = df.index.hour
    is_open_bar = (hours == US_OPEN_HOUR)
    is_last_session_bar = (hours == US_LAST_SESSION_HOUR)

    close_vals = close.values
    prev_close_vals = prev_close.values
    n = len(df)

    ret_noche = np.full(n, np.nan)
    last_session_close = np.nan  # close de la última barra de sesión vista hasta ahora (pasado)

    for i in range(n):
        if is_open_bar[i]:
            if not np.isnan(last_session_close) and not np.isnan(prev_close_vals[i]):
                ret_noche[i] = np.log(prev_close_vals[i] / last_session_close)
        if is_last_session_bar[i]:
            last_session_close = close_vals[i]

    ret_noche = pd.Series(ret_noche, index=df.index)
    is_open_bar = pd.Series(is_open_bar, index=df.index)

    return atr_pct, ret_noche, is_open_bar


def indicators(df, atr_len, gap_atr, target_atr, stop_atr, max_hold):
    atr_pct, ret_noche, is_open_bar = _session_context(df, atr_len)

    gap_threshold = -gap_atr * atr_pct  # umbral del tramo nocturno en unidades de ATR/close
    target_level_pct = target_atr * atr_pct
    stop_level_pct = -stop_atr * atr_pct

    out = pd.DataFrame(index=df.index)
    out["atr_pct"] = atr_pct
    out["ret_noche"] = ret_noche
    out["is_open_bar"] = is_open_bar.astype(float)
    out["gap_threshold"] = gap_threshold
    out["target_level_pct"] = target_level_pct
    out["stop_level_pct"] = stop_level_pct
    out["max_hold"] = float(max_hold)
    return out


def generate_signals(df, atr_len, gap_atr, target_atr, stop_atr, max_hold):
    ind = indicators(df, atr_len, gap_atr, target_atr, stop_atr, max_hold)

    close = df["close"].values
    ret_noche = ind["ret_noche"].values
    gap_threshold = ind["gap_threshold"].values
    atr_pct = ind["atr_pct"].values
    is_open_bar = ind["is_open_bar"].values.astype(bool)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    # señal cruda de disparo en la barra de apertura de sesión de EE. UU.
    raw_setup = (
        is_open_bar
        & ~np.isnan(ret_noche)
        & ~np.isnan(gap_threshold)
        & (ret_noche <= gap_threshold)
    )

    in_position = False
    entry_price = np.nan
    entry_atr_pct = np.nan
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            target_price = entry_price * (1.0 + target_atr * entry_atr_pct)
            stop_price = entry_price * (1.0 - stop_atr * entry_atr_pct)

            hit_target = close[i] >= target_price
            hit_stop = close[i] <= stop_price
            hit_clock = bars_in_trade >= max_hold

            if hit_target or hit_stop or hit_clock:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr_pct = np.nan
                bars_in_trade = 0
            # mientras esté en posición no se evalúan nuevas entradas (una sola a la vez)
            continue

        if raw_setup[i] and not np.isnan(atr_pct[i]):
            entries[i] = True
            in_position = True
            entry_price = close[i]
            entry_atr_pct = atr_pct[i]
            bars_in_trade = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits