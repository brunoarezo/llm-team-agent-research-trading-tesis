import pandas as pd
import numpy as np
import math

# -----------------------------------------------------------------------
# Parámetros libres (máx. 5). look_n, trend_ma y atr_len quedan fijos como
# constantes internas razonables (20, 240 y 20 barras respectivamente) para
# respetar el límite de 5 parámetros sin perder los mecanismos de la tesis.
# -----------------------------------------------------------------------
PARAM_SPACE = {
    "vol_n": (8, 80, "int"),
    "hi_q": (0.60, 0.97, "float"),
    "lo_q": (0.20, 0.65, "float"),
    "hold_bars": (4, 50, "int"),
    "stop_atr": (0.5, 3.5, "float"),
}

_LOOK_N = 20       # ventana (barras) en la que se busca el pico reciente de vol
_TREND_MA = 240    # SMA de tendencia larga (filtro de régimen)
_ATR_LEN = 20      # longitud del ATR usado para el stop


def _percentile_rank(window: np.ndarray) -> float:
    # percentil del último valor dentro de la propia ventana (solo pasado,
    # incluyendo la barra actual, que ya está cerrada).
    last = window[-1]
    return float((window <= last).mean())


def indicators(df, vol_n, hi_q, lo_q, hold_bars, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # retorno logarítmico de barra
    r = np.log(close / close.shift(1))

    # volatilidad realizada reciente
    v = r.rolling(vol_n, min_periods=vol_n).std()

    # percentil de v_t dentro de sus últimas 500 observaciones cerradas
    p = v.rolling(500, min_periods=max(vol_n * 2, 30)).apply(
        _percentile_rank, raw=True
    )

    # marca de "pico reciente" dentro de las últimas _LOOK_N barras (sin incluir
    # información futura: para cada t solo mira p en [t-_LOOK_N+1, t])
    pico_reciente = (p > hi_q).rolling(_LOOK_N, min_periods=1).max().astype(bool)

    # filtro de tendencia larga
    trend_sma = close.rolling(_TREND_MA, min_periods=_TREND_MA).mean()

    # ATR clásico (Wilder simplificado con media móvil simple)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(_ATR_LEN, min_periods=_ATR_LEN).mean()

    out = pd.DataFrame(
        {
            "log_ret": r,
            "vol_real": v,
            "vol_pct": p,
            "pico_reciente": pico_reciente.astype(float),
            "trend_sma": trend_sma,
            "atr": atr,
        },
        index=df.index,
    )
    return out


def generate_signals(df, vol_n, hi_q, lo_q, hold_bars, stop_atr):
    ind = indicators(df, vol_n, hi_q, lo_q, hold_bars, stop_atr)
    close = df["close"]

    p = ind["vol_pct"]
    pico_reciente = ind["pico_reciente"] > 0.5
    trend_sma = ind["trend_sma"]
    atr = ind["atr"]

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.values
    p_vals = p.values
    pico_vals = pico_reciente.values
    trend_vals = trend_sma.values
    atr_vals = atr.values

    in_position = False
    entry_idx = -1
    entry_close = np.nan

    for t in range(n):
        if not np.isfinite(p_vals[t]) or not np.isfinite(trend_vals[t]) or not np.isfinite(atr_vals[t]):
            continue

        if in_position:
            bars_held = t - entry_idx
            cond_time = bars_held >= hold_bars
            cond_stop = close_vals[t] < (entry_close - stop_atr * atr_vals[t])
            cond_vol_back = p_vals[t] > hi_q

            if cond_time or cond_stop or cond_vol_back:
                exits[t] = True
                in_position = False
                entry_idx = -1
                entry_close = np.nan
            continue

        # sin posición abierta: evaluar entrada
        cond_pico = bool(pico_vals[t])
        cond_normalizacion = p_vals[t] < lo_q
        cond_trend = close_vals[t] > trend_vals[t]

        if cond_pico and cond_normalizacion and cond_trend:
            entries[t] = True
            in_position = True
            entry_idx = t
            entry_close = close_vals[t]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits