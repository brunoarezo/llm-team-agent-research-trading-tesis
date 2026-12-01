import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "w_r": (20, 110, "int"),
    "m_t": (0.6, 1.8, "float"),
    "stop_atr": (1.0, 3.0, "float"),
}


def _rolling_ols_slope(y, window):
    """Pendiente de minimos cuadrados de y sobre un indice entero 0..window-1,
    calculada sobre cada ventana rolling, sin informacion futura."""
    n = window
    x = np.arange(n, dtype=float)
    x_mean = x.mean()
    sxx = np.sum((x - x_mean) ** 2)

    def slope_fn(arr):
        if np.any(np.isnan(arr)):
            return np.nan
        y_mean = arr.mean()
        sxy = np.sum((x - x_mean) * (arr - y_mean))
        return sxy / sxx

    return y.rolling(window=n).apply(slope_fn, raw=True)


def indicators(df, w_r, m_t, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    log_close = np.log(close)

    # retornos log de barra a barra, usando w_r barras cerradas hasta la actual
    r = np.log(close / close.shift(1))
    sigma_bar = r.rolling(window=w_r).std(ddof=1)

    # pendiente de regresion OLS del log(close) sobre indice, en ventana w_r
    b = _rolling_ols_slope(log_close, w_r)

    tau = (b * w_r) / (sigma_bar * math.sqrt(w_r))

    # ATR20 (rango verdadero medio de 20 barras), para congelar en entrada
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr20 = tr.rolling(window=20).mean()

    out = pd.DataFrame(index=df.index)
    out["log_close"] = log_close
    out["r"] = r
    out["sigma_bar"] = sigma_bar
    out["b_slope"] = b
    out["tau"] = tau
    out["atr20"] = atr20
    return out


def generate_signals(df, w_r, m_t, stop_atr):
    close = df["close"]
    idx = df.index
    n = len(df)

    ind = indicators(df, w_r, m_t, stop_atr)
    tau = ind["tau"]
    atr20 = ind["atr20"]

    # Detectar barras de las 00:00 para descartar/aplazar senales en ellas
    try:
        hours = idx.hour
        is_midnight = (hours == 0)
    except AttributeError:
        is_midnight = pd.Series(False, index=idx).values

    tau_vals = tau.to_numpy()
    atr_vals = atr20.to_numpy()
    close_vals = close.to_numpy()
    is_midnight = np.asarray(is_midnight)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    hold_horizon = 18  # tope constante de tenencia, 3 jornadas de 4h x 6 ...

    in_position = False
    entry_idx = -1
    atr_entry = np.nan
    running_max_close = -np.inf

    for i in range(n):
        if not in_position:
            raw_condition = (
                not np.isnan(tau_vals[i])
                and tau_vals[i] >= m_t
            )
            # la senal nacida en la barra de las 00:00 se descarta (no se traslada)
            if raw_condition and not is_midnight[i]:
                if not np.isnan(atr_vals[i]):
                    entries[i] = True
                    in_position = True
                    entry_idx = i
                    atr_entry = atr_vals[i]
                    running_max_close = close_vals[i]
                    continue
        else:
            running_max_close = max(running_max_close, close_vals[i])

            bars_held = i - entry_idx
            stop_triggered = (
                not np.isnan(atr_entry)
                and close_vals[i] <= (running_max_close - stop_atr * atr_entry)
            )
            time_triggered = bars_held >= hold_horizon

            exit_raw = stop_triggered or time_triggered

            if exit_raw:
                if is_midnight[i] and i + 1 < n:
                    # salida aplazada a la siguiente barra si cae en las 00:00
                    continue
                else:
                    exits[i] = True
                    in_position = False
                    entry_idx = -1
                    atr_entry = np.nan
                    running_max_close = -np.inf

    entries_s = pd.Series(entries, index=idx)
    exits_s = pd.Series(exits, index=idx)
    return entries_s, exits_s