import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (18, 21, "int"),
    "umbral_ret": (0.3, 2.5, "float"),
    "n_atr": (5, 30, "int"),
    "hold_bars": (2, 6, "int"),
}


def indicators(df, hora_entrada, umbral_ret, n_atr, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=int(n_atr), min_periods=int(n_atr)).mean()

    hour = df.index.hour
    is_us_session_start = hour == 13

    # Retorno de referencia de inicio de sesión americana: close en la barra
    # de las 13 UTC (o el último valor conocido de esa ancla, propagado hacia
    # adelante sin usar información futura).
    session_anchor = close.where(is_us_session_start)
    session_anchor = session_anchor.ffill()

    # Retorno acumulado de la sesión americana hasta la barra CERRADA anterior
    ret_sesion = (close.shift(1) - session_anchor.shift(1)) / session_anchor.shift(1)
    ret_sesion_atr = ret_sesion * close.shift(1) / atr.shift(1)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["session_anchor"] = session_anchor
    out["ret_sesion"] = ret_sesion
    out["ret_sesion_atr"] = ret_sesion_atr
    out["hour"] = hour
    return out


def generate_signals(df, hora_entrada, umbral_ret, n_atr, hold_bars):
    ind = indicators(df, hora_entrada, umbral_ret, n_atr, hold_bars)

    hour = ind["hour"]
    ret_sesion_atr = ind["ret_sesion_atr"]

    condicion_hora = hour == int(hora_entrada)
    condicion_caida = ret_sesion_atr < -float(umbral_ret)

    entries = (condicion_hora & condicion_caida).fillna(False)

    n = len(df)
    exit_idx = np.zeros(n, dtype=bool)
    entry_positions = np.flatnonzero(entries.to_numpy())
    hb = int(hold_bars)
    for pos in entry_positions:
        target = pos + hb
        if target < n:
            exit_idx[target] = True

    exits = pd.Series(exit_idx, index=df.index)

    return entries, exits