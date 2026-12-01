import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n": (36, 220, "int"),
    "u_in": (0.84, 0.97, "float"),
    "u_out": (0.1, 0.3, "float"),
}


def _rolling_quantile_excl(close, window, q):
    # Cuantil empirico de close[t-window .. t-1], SIN incluir la barra t.
    # Se calcula desplazando la serie una barra y aplicando rolling quantile
    # sobre la ventana de tamaño `window` que termina en t-1.
    shifted = close.shift(1)
    return shifted.rolling(window=window, min_periods=window).quantile(q, interpolation="linear")


def indicators(df, n, u_in, u_out):
    close = df["close"]
    m = int(round(n / 2))
    if m < 1:
        m = 1

    q_in_level = _rolling_quantile_excl(close, n, u_in)
    q_out_level = _rolling_quantile_excl(close, m, u_out)

    out = pd.DataFrame(index=df.index)
    out["q_in_level"] = q_in_level
    out["q_out_level"] = q_out_level
    out["close"] = close
    return out


def generate_signals(df, n, u_in, u_out):
    close = df["close"]
    idx = df.index
    m = int(round(n / 2))
    if m < 1:
        m = 1
    cycle_budget = 6 * n

    q_in_level = _rolling_quantile_excl(close, n, u_in)
    q_out_level = _rolling_quantile_excl(close, m, u_out)

    raw_entry_cond = (close > q_in_level) & q_in_level.notna()
    raw_exit_cond = (close < q_out_level) & q_out_level.notna()

    # Detectar barras a las 00:00 del broker (no se puede operar en ellas).
    is_midnight = (idx.hour == 0) & (idx.minute == 0)

    entries = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    in_position = False
    bars_in_trade = 0
    n_bars = len(idx)

    for i in range(n_bars):
        if in_position:
            bars_in_trade += 1
            exit_signal = bool(raw_exit_cond.iloc[i]) or (bars_in_trade >= cycle_budget)
            if exit_signal:
                if is_midnight[i]:
                    # No se puede salir en la barra de medianoche: se difiere
                    # a la siguiente barra (se mantiene en posicion por ahora).
                    pass
                else:
                    exits.iloc[i] = True
                    in_position = False
                    bars_in_trade = 0
        else:
            if bool(raw_entry_cond.iloc[i]):
                if is_midnight[i]:
                    # No se abre posicion en la barra de medianoche: se
                    # descarta y se reevalua en la siguiente barra.
                    pass
                else:
                    entries.iloc[i] = True
                    in_position = True
                    bars_in_trade = 0

    return entries, exits