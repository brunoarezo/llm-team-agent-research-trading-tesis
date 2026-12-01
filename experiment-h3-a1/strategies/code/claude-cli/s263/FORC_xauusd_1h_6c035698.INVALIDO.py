import numpy as np
import pandas as pd
import math

# --- Constantes fijas (no forman parte del espacio de búsqueda) -----------
ATR_N = 14        # ventana del ATR
K_DROP = 4        # barras hacia atrás para medir la caída (≈4h)
HORA_INI = 22     # inicio ventana asiática (hora UTC), envuelve medianoche
HORA_FIN = 7      # fin ventana asiática (hora UTC)
TAKE_ATR = 2.0    # take profit fijo en múltiplos de ATR

PARAM_SPACE = {
    "m_drop": (0.5, 4.0, "float"),
    "exp_atr": (0.8, 2.5, "float"),
    "n_tend": (20, 300, "int"),
    "hold_bars": (6, 72, "int"),
    "stop_atr": (0.5, 4.0, "float"),
}


def _compute_raw(df, n_tend):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    # True range de cada barra (usa solo la barra actual y el cierre previo)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # ATR calculado con barras estrictamente anteriores a la actual (shift(1))
    # para no contaminar la comparación de expansión con la propia barra.
    atr = tr.rolling(ATR_N, min_periods=ATR_N).mean().shift(1)

    log_close = np.log(close)
    ret_k = log_close - log_close.shift(K_DROP)

    sma_tend = close.rolling(n_tend, min_periods=n_tend).mean()

    drop_threshold = -1.0 * (atr / close) * math.sqrt(K_DROP)

    return tr, atr, ret_k, sma_tend, drop_threshold


def indicators(df, m_drop, exp_atr, n_tend, hold_bars, stop_atr):
    tr, atr, ret_k, sma_tend, drop_threshold = _compute_raw(df, n_tend)

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr"] = atr
    out["ret_k"] = ret_k
    out["sma_tend"] = sma_tend
    out["drop_threshold"] = m_drop * drop_threshold
    out["tr_over_atr"] = tr / atr
    return out


def generate_signals(df, m_drop, exp_atr, n_tend, hold_bars, stop_atr):
    tr, atr, ret_k, sma_tend, drop_threshold = _compute_raw(df, n_tend)
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # (a) caída reciente desproporcionada respecto a la volatilidad normal
    cond_drop = ret_k < (m_drop * drop_threshold)

    # (b) expansión de volatilidad concurrente en la última barra cerrada
    cond_expansion = tr > (exp_atr * atr)

    # (c) filtro de tendencia: solo comprar la caída si el mercado de fondo
    #     sigue alcista (si no, la caída sí es información)
    cond_trend = close > sma_tend

    # Ventana horaria asiática, con manejo correcto del cruce de medianoche
    hour = df.index.hour
    if HORA_INI <= HORA_FIN:
        in_session = (hour >= HORA_INI) & (hour <= HORA_FIN)
    else:
        in_session = (hour >= HORA_INI) | (hour <= HORA_FIN)
    in_session = pd.Series(in_session, index=df.index)

    raw_entry = (cond_drop & cond_expansion & cond_trend & in_session).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_arr = close.to_numpy()
    high_arr = high.to_numpy()
    low_arr = low.to_numpy()
    atr_arr = atr.to_numpy()
    raw_entry_arr = raw_entry.to_numpy()

    in_position = False
    entry_price = 0.0
    entry_atr = 0.0
    entry_bar = -1

    for i in range(n):
        if in_position:
            bars_held = i - entry_bar
            hit_stop = low_arr[i] <= (entry_price - stop_atr * entry_atr)
            hit_take = high_arr[i] >= (entry_price + TAKE_ATR * entry_atr)
            time_exit = bars_held >= hold_bars
            if hit_stop or hit_take or time_exit:
                exits[i] = True
                in_position = False
            continue

        a = atr_arr[i]
        if raw_entry_arr[i] and not np.isnan(a) and a > 0:
            entries[i] = True
            in_position = True
            entry_price = close_arr[i]
            entry_atr = a
            entry_bar = i

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits