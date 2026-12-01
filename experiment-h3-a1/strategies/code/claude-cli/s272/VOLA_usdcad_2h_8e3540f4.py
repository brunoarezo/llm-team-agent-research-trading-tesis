import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (5, 30, "int"),            # ventana de rango / de la última pata / de ATR
    "lookback": (50, 300, "int"),   # ventana para el percentil de compresión
    "pct": (0.05, 0.4, "float"),    # percentil que define "compresión extrema"
    "exp_mult": (1.2, 3.0, "float"),# múltiplo de ATR que define "expansión"
    "hold_max": (5, 60, "int"),     # barras máximas en posición
}


def indicators(df, n, lookback, pct, exp_mult, hold_max):
    n = int(n)
    lookback = int(lookback)

    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Rango relativo del rango realizado en las últimas n barras (incluye la actual).
    roll_high = high.rolling(n).max()
    roll_low = low.rolling(n).min()
    range_rel = (roll_high - roll_low) / close

    # Percentil (rango 0-1) del valor actual de range_rel dentro de las últimas
    # 'lookback' barras: usa solo datos pasados y la barra actual, sin fuga futura.
    def _pct_rank(x):
        if len(x) < 2:
            return np.nan
        return float((x[:-1] < x[-1]).sum()) / (len(x) - 1)

    range_rel_rank = range_rel.rolling(lookback).apply(_pct_rank, raw=True)

    # Signo del último tramo dentro de la compresión.
    last_leg = close - close.shift(n)

    # Rango verdadero (true range) clásico.
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # Media de rango verdadero de las últimas n barras (referencia de "normalidad").
    atr = tr.rolling(n).mean()

    out = pd.DataFrame(index=df.index)
    out["range_rel"] = range_rel
    out["range_rel_rank"] = range_rel_rank
    out["last_leg"] = last_leg
    out["true_range"] = tr
    out["atr"] = atr
    return out


def generate_signals(df, n, lookback, pct, exp_mult, hold_max):
    n = int(n)
    lookback = int(lookback)
    hold_max = int(hold_max)

    ind = indicators(df, n, lookback, pct, exp_mult, hold_max)

    compression = (ind["range_rel_rank"] <= pct).fillna(False)
    bullish_leg = (ind["last_leg"] > 0).fillna(False)
    entries = (compression & bullish_leg).to_numpy()

    tr = ind["true_range"].to_numpy()
    # ATR calculado con barras estrictamente anteriores a la actual (sin la barra
    # en curso), para comparar el TR de la barra actual contra la "normalidad" previa.
    atr_prior = ind["atr"].shift(1).to_numpy()
    expansion = np.where(
        np.isnan(atr_prior), False, tr > (exp_mult * atr_prior)
    )

    n_bars = len(df)
    exits_arr = np.zeros(n_bars, dtype=bool)

    in_position = False
    bars_held = 0
    for i in range(n_bars):
        if in_position:
            bars_held += 1
            if expansion[i] or bars_held >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
        else:
            if entries[i]:
                in_position = True
                bars_held = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits_arr, index=df.index)
    return entries_s, exits_s