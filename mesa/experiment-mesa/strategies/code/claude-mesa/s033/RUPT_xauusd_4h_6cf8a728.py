import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n": (8, 20, "int"),
    "dd_max": (0.3, 1.0, "float"),
    "hold": (4, 20, "int"),
}


def _atr(df, period=20):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(window=period, min_periods=period).mean()


def indicators(df, n, dd_max, hold):
    close = df["close"]
    atr20 = _atr(df, 20)

    # Techo rodante de cierres: máximo de los n cierres ANTERIORES a la barra actual
    techo = close.shift(1).rolling(window=n, min_periods=n).max()

    # ATR20 calculado hasta la barra anterior a la de señal
    atr_prev = atr20.shift(1)

    magnitud = close - (techo + 0.5 * atr_prev)

    # Textura: retroceso máximo del camino hasta el techo, sobre la ventana
    # formada por los n cierres anteriores + el cierre de la barra de señal.
    # Usamos una ventana de n+1 barras (incluye la barra actual) para construir
    # el máximo rodante acumulado y el drawdown dentro de esa ventana, sin
    # mirar nada posterior a la barra actual.
    window = n + 1
    roll_max_cum = close.rolling(window=window, min_periods=window).apply(
        lambda x: np.maximum.accumulate(x), raw=True
    ) if False else None

    # Cálculo explícito y vectorizable del dd normalizado, barra a barra,
    # sin usar información futura: para cada posición i, tomamos la ventana
    # [i-n, i] de cierres, calculamos el máximo acumulado dentro de esa
    # ventana (hacia adelante dentro de la ventana, es decir desde el inicio
    # de la ventana hasta cada punto de la propia ventana) y el drawdown
    # respecto a ese máximo acumulado, normalizado por ATR20 congelado en
    # atr_prev; luego tomamos el máximo de ese drawdown dentro de la ventana.
    n_len = len(close)
    dd_arr = np.full(n_len, np.nan)
    close_vals = close.values
    atr_vals = atr_prev.values

    for i in range(window - 1, n_len):
        seg = close_vals[i - window + 1: i + 1]
        a = atr_vals[i]
        if np.isnan(a) or a <= 0:
            continue
        run_max = np.maximum.accumulate(seg)
        dd_seg = (run_max - seg) / a
        dd_arr[i] = np.max(dd_seg)

    dd = pd.Series(dd_arr, index=df.index)
    dd_norm = dd / math.sqrt(n / 8.0)

    out = pd.DataFrame(index=df.index)
    out["techo"] = techo
    out["atr20_prev"] = atr_prev
    out["magnitud"] = magnitud
    out["dd"] = dd
    out["dd_norm"] = dd_norm
    out["dd_max"] = dd_max
    return out


def generate_signals(df, n, dd_max, hold):
    close = df["close"]
    ind = indicators(df, n, dd_max, hold)

    cond_magnitud = ind["magnitud"] > 0
    cond_textura = ind["dd_norm"] <= dd_max

    raw_entry = cond_magnitud & cond_textura
    raw_entry = raw_entry.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    atr20 = _atr(df, 20)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_in_trade = 0

    idx = df.index
    n_bars = len(idx)

    for i in range(n_bars):
        if in_position:
            bars_in_trade += 1
            c = close.iloc[i]

            stop_hit = (not np.isnan(entry_atr)) and (c <= entry_price - 2.0 * entry_atr)
            time_hit = bars_in_trade >= hold

            if stop_hit or time_hit:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_in_trade = 0
            continue

        if raw_entry.iloc[i]:
            entries.iloc[i] = True
            in_position = True
            entry_price = close.iloc[i]
            entry_atr = atr20.iloc[i] if i > 0 else np.nan
            bars_in_trade = 0

    return entries, exits