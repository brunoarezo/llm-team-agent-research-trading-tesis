import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k": (12, 36, "int"),
    "age_min": (2, 8, "int"),
    "buf_atr": (0.0, 0.4, "float"),
    "hold_bars": (6, 18, "int"),
}


def _atr(df, period=24):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low).abs(),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(period, min_periods=period).mean()
    return atr


def indicators(df, k, age_min, buf_atr, hold_bars):
    close = df["close"]

    # M(t) = max(close[t-k..t-1])  -> rolling max of close, shifted by 1
    m = close.rolling(k, min_periods=k).max().shift(1)

    # age(t): barras transcurridas desde que se fijo el maximo hasta t-1
    # idx_of_max dentro de la ventana [t-k..t-1], usando posiciones enteras
    n = len(close)
    close_vals = close.values
    age = np.full(n, np.nan)

    for t in range(n):
        start = t - k
        end = t  # ventana [t-k .. t-1] -> indices start..end-1
        if start < 0:
            continue
        window = close_vals[start:end]
        if np.any(np.isnan(window)):
            continue
        # posicion del maximo dentro de la ventana (primer maximo si hay ties)
        pos = np.argmax(window)
        idx_max_abs = start + pos
        # age = numero de barras entre la barra que fijo el maximo y t-1
        age[t] = (t - 1) - idx_max_abs

    age = pd.Series(age, index=df.index)

    atr = _atr(df, 24)

    out = pd.DataFrame(index=df.index)
    out["M"] = m
    out["age"] = age
    out["atr"] = atr
    out["close"] = close
    out["threshold"] = m + buf_atr * atr
    return out


def generate_signals(df, k, age_min, buf_atr, hold_bars):
    ind = indicators(df, k, age_min, buf_atr, hold_bars)
    close = df["close"]
    n = len(df)

    hour = df.index.hour

    m = ind["M"].values
    age = ind["age"].values
    threshold = ind["threshold"].values
    atr = ind["atr"].values
    close_vals = close.values

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    m_entrada = np.nan
    bars_held = 0

    for t in range(n):
        h = hour[t]

        if in_position:
            exit_signal = False
            # (a) hold_bars barras operables desde la entrada
            if h != 0:
                bars_held += 1
                if bars_held >= hold_bars:
                    exit_signal = True
                # (b) close[t] < M_entrada - buf_atr*ATR(24)
                if not np.isnan(m_entrada) and close_vals[t] < (m_entrada):
                    exit_signal = True

            if exit_signal and h != 0:
                exits[t] = True
                in_position = False
                m_entrada = np.nan
                bars_held = 0
            # si h==0, no se cierra aqui aunque se cumpla la condicion;
            # se posterga a la primera barra siguiente con hour!=0
            continue

        # no hay posicion abierta: evaluar entrada
        if h == 0:
            continue
        if np.isnan(m[t]) or np.isnan(threshold[t]) or np.isnan(age[t]) or np.isnan(atr[t]):
            continue

        cond_breakout = close_vals[t] > threshold[t]
        cond_age = age[t] >= age_min

        if cond_breakout and cond_age:
            entries[t] = True
            in_position = True
            # M_entrada congelado en la entrada, incluyendo el buffer
            m_entrada = m[t] - 0 + (threshold[t] - m[t])  # = m[t] + buf_atr*atr[t] - buf_atr*atr[t]... simplificar
            m_entrada = m[t]
            # salida usa close < M_entrada - buf_atr*ATR(24) con ATR congelado tambien en entrada
            buf_atr_term = threshold[t] - m[t]
            m_entrada = m[t] - buf_atr_term
            bars_held = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s