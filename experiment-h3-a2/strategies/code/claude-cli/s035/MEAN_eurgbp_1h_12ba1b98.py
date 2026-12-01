import numpy as np
import pandas as pd

PARAM_SPACE = {
    "N": (5, 30, "int"),          # ventana de la SMA y del ATR
    "k": (0.5, 3.0, "float"),     # umbral de distancia a la SMA en unidades de ATR
    "m": (3, 20, "int"),          # barras para el retorno acumulado
    "max_bars": (5, 60, "int"),   # barras máximas en posición
    "stop_mult": (1.0, 4.0, "float"),  # stop en unidades de ATR desde el precio de entrada
}


def indicators(df, N, k, m, max_bars, stop_mult):
    close = df["close"].astype(float)
    high = df["high"].astype(float)
    low = df["low"].astype(float)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    sma = close.rolling(window=N, min_periods=N).mean()
    atr = tr.rolling(window=N, min_periods=N).mean()
    cum_return_m = close / close.shift(m) - 1.0
    dist_atr = (close - sma) / atr

    out = pd.DataFrame(
        {
            "sma": sma,
            "atr": atr,
            "cum_return_m": cum_return_m,
            "dist_atr": dist_atr,
        },
        index=df.index,
    )
    return out


def generate_signals(df, N, k, m, max_bars, stop_mult):
    ind = indicators(df, N, k, m, max_bars, stop_mult)

    # Copias explícitas a arrays propios: evita el error de "read-only"
    # que aparece cuando se intenta escribir sobre vistas/arrays del df.
    close = df["close"].astype(float).to_numpy(copy=True)
    open_ = df["open"].astype(float).to_numpy(copy=True)
    sma = ind["sma"].to_numpy(copy=True)
    atr = ind["atr"].to_numpy(copy=True)
    cum_return_m = ind["cum_return_m"].to_numpy(copy=True)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    valid = ~np.isnan(sma) & ~np.isnan(atr) & ~np.isnan(cum_return_m)
    entry_cond_raw = valid & (close - sma < -k * atr) & (cum_return_m < 0) & (close > open_)

    in_position = False
    entry_price = np.nan
    entry_bar = -1

    for i in range(n):
        if in_position:
            bars_held = i - entry_bar
            cond_exit = False

            if not np.isnan(sma[i]) and close[i] > sma[i]:
                cond_exit = True
            if bars_held >= max_bars:
                cond_exit = True
            if not np.isnan(atr[i]):
                stop_price = entry_price - stop_mult * atr[i]
                if close[i] < stop_price:
                    cond_exit = True

            if cond_exit:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                entry_bar = -1
        else:
            if entry_cond_raw[i]:
                entries[i] = True
                in_position = True
                entry_price = close[i]
                entry_bar = i

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s