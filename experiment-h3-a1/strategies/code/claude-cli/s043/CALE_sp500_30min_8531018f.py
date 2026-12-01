import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (14, 20, "int"),
    "umbral_ret": (0.0005, 0.01, "float"),
    "vol_max": (0.002, 0.03, "float"),
    "hold_bars": (1, 6, "int"),
}


def _session_return_prev_bar(df):
    # Retorno acumulado desde la apertura de la sesion hasta el cierre de
    # la barra ANTERIOR (dato ya materializado en el momento de decidir).
    day = df.index.normalize()
    session_open = df.groupby(day)["open"].transform("first")
    ret_to_close = (df["close"] / session_open) - 1.0
    return ret_to_close.shift(1)


def _avg_true_range(df, n):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=n, min_periods=n).mean()
    # Normalizado por el precio para comparar con un umbral estable en el tiempo.
    return atr / df["close"]


def indicators(df, hora_entrada, umbral_ret, vol_max, hold_bars):
    out = pd.DataFrame(index=df.index)
    out["ret_sesion_prev_bar"] = _session_return_prev_bar(df)
    out["atr_rel"] = _avg_true_range(df, 5)
    out["hora"] = df.index.hour
    out["es_hora_entrada"] = (out["hora"] == hora_entrada).astype(int)
    return out


def generate_signals(df, hora_entrada, umbral_ret, vol_max, hold_bars):
    ind = indicators(df, hora_entrada, umbral_ret, vol_max, hold_bars)

    es_hora = ind["hora"] == hora_entrada
    ret_ok = ind["ret_sesion_prev_bar"] > umbral_ret
    vol_ok = ind["atr_rel"] <= vol_max

    entries = (es_hora & ret_ok & vol_ok).fillna(False)

    # Salida: hold_bars barras despues de cada entrada.
    n = len(df)
    exit_idx = np.zeros(n, dtype=bool)
    entry_positions = np.flatnonzero(entries.to_numpy())
    for pos in entry_positions:
        target = pos + hold_bars
        if target < n:
            exit_idx[target] = True
        else:
            exit_idx[n - 1] = True

    exits = pd.Series(exit_idx, index=df.index)

    return entries, exits