import pandas as pd
import numpy as np

PARAM_SPACE = {
    "don_n": (10, 40, "int"),        # ventana de ruptura de Donchian (barras 4h)
    "wait_n": (2, 10, "int"),        # barras de espera tras la ruptura para el retroceso superficial
    "pull_frac": (0.1, 1.0, "float"),# fracción de ATR tolerada en el retroceso antes de invalidar
    "atr_n": (7, 28, "int"),         # periodo del ATR
    "max_hold": (15, 60, "int"),     # hold máximo en barras 4h
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, don_n, wait_n, pull_frac, atr_n, max_hold):
    high = df["high"]
    close = df["close"]

    # Nivel de ruptura: máximo de las don_n barras ANTERIORES (excluye la barra actual).
    donchian_level = high.shift(1).rolling(don_n, min_periods=don_n).max()

    tr = _true_range(df)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    ma_period = max(2, don_n // 2)
    exit_ma = close.rolling(ma_period, min_periods=ma_period).mean()

    breakout_event = (close > donchian_level).astype(float)

    out = pd.DataFrame(index=df.index)
    out["donchian_level"] = donchian_level
    out["atr"] = atr
    out["exit_ma"] = exit_ma
    out["breakout_event"] = breakout_event
    return out


def generate_signals(df, don_n, wait_n, pull_frac, atr_n, max_hold):
    ind = indicators(df, don_n, wait_n, pull_frac, atr_n, max_hold)
    donchian_level = ind["donchian_level"].to_numpy()
    atr = ind["atr"].to_numpy()
    exit_ma = ind["exit_ma"].to_numpy()

    close = df["close"].to_numpy()
    low = df["low"].to_numpy()
    n = len(df)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_level = np.nan

    # Estado del evento de ruptura pendiente (ventana de retroceso superficial).
    pending = False
    pend_level = np.nan
    pend_atr = np.nan
    pend_start = -1
    pend_min_low = np.inf
    pend_closed_below = False

    for i in range(n):
        level_i = donchian_level[i]
        atr_i = atr[i]

        if in_position:
            stop_level = entry_level - 1.0 * atr_i if not np.isnan(atr_i) else np.nan
            cond_stop = (not np.isnan(stop_level)) and (close[i] < stop_level)
            cond_ma = (not np.isnan(exit_ma[i])) and (close[i] < exit_ma[i])
            cond_time = (i - entry_idx) >= max_hold

            if cond_stop or cond_ma or cond_time:
                exits[i] = True
                in_position = False
                entry_idx = -1
                entry_level = np.nan
            continue

        if not pending:
            if (not np.isnan(level_i)) and (not np.isnan(atr_i)) and close[i] > level_i:
                pending = True
                pend_level = level_i
                pend_atr = atr_i
                pend_start = i
                pend_min_low = low[i]
                pend_closed_below = False
            continue

        bars_since = i - pend_start

        if bars_since > wait_n:
            # Ventana agotada sin entrada: se anula el evento.
            pending = False
            if (not np.isnan(level_i)) and (not np.isnan(atr_i)) and close[i] > level_i:
                pending = True
                pend_level = level_i
                pend_atr = atr_i
                pend_start = i
                pend_min_low = low[i]
                pend_closed_below = False
            continue

        pend_min_low = min(pend_min_low, low[i])
        shallow_ok = pend_min_low >= (pend_level - pull_frac * pend_atr)

        if not shallow_ok:
            # El retroceso fue más profundo que pull_frac*ATR: hay oferta esperando, se anula.
            pending = False
            continue

        if close[i] < pend_level:
            pend_closed_below = True
            continue

        if pend_closed_below and close[i] > pend_level:
            entries[i] = True
            in_position = True
            entry_idx = i
            entry_level = pend_level
            pending = False

    return pd.Series(entries, index=df.index), pd.Series(exits, index=df.index)