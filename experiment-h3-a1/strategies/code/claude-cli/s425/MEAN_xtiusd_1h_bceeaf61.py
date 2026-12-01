import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback": (6, 60, "int"),
    "vol_pctile": (50, 90, "float"),
    "hold_bars": (2, 20, "int"),
    "target_mult": (0.5, 3.0, "float"),
    "stop_mult": (0.5, 3.0, "float"),
}


def indicators(df, lookback, vol_pctile, hold_bars, target_mult, stop_mult):
    low = df["low"]
    high = df["high"]
    close = df["close"]
    volume = df["volume"]

    # mínimo del rango previo (sin incluir la barra actual)
    range_low = low.shift(1).rolling(window=lookback, min_periods=lookback).min()

    # ATR(50) clásico, usando solo datos pasados (incluye la barra actual
    # porque el ATR se calcula con high/low/close ya cerrados de esa barra,
    # algo disponible en el momento del cierre que dispara la señal)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr50 = tr.rolling(window=50, min_periods=50).mean()

    # percentil del volumen de tics dentro de las últimas 200 barras,
    # calculado de forma causal (rolling rank)
    def _rolling_pct_rank(x):
        if len(x) < 2:
            return np.nan
        last = x[-1]
        return 100.0 * (x <= last).sum() / len(x)

    vol_rank = volume.rolling(window=200, min_periods=50).apply(
        _rolling_pct_rank, raw=True
    )

    # distancia bajo el nivel roto (perforación) y recuperación dentro de la barra
    breach_depth = (range_low - low).clip(lower=0)
    recovery = (close - range_low)

    out = pd.DataFrame(
        {
            "range_low": range_low,
            "atr50": atr50,
            "vol_rank": vol_rank,
            "breach_depth": breach_depth,
            "recovery": recovery,
        },
        index=df.index,
    )
    return out


def generate_signals(df, lookback, vol_pctile, hold_bars, target_mult, stop_mult):
    close = df["close"]
    low = df["low"]

    ind = indicators(df, lookback, vol_pctile, hold_bars, target_mult, stop_mult)
    range_low = ind["range_low"]
    atr50 = ind["atr50"]
    vol_rank = ind["vol_rank"]

    valid = range_low.notna() & atr50.notna() & vol_rank.notna()

    breached = low < range_low
    recovered = close > range_low
    high_vol = vol_rank >= vol_pctile

    entries = valid & breached & recovered & high_vol
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = close.to_numpy()
    low_vals = low.to_numpy()
    atr_vals = atr50.to_numpy()

    for i in entry_idx:
        entry_close = close_vals[i]
        entry_atr = atr_vals[i]
        if not np.isfinite(entry_atr):
            continue
        signal_low = low_vals[i]
        target_price = entry_close + target_mult * entry_atr
        stop_price = signal_low - stop_mult * entry_atr

        end = min(i + hold_bars, n - 1)
        exit_j = end  # salida por tiempo por defecto
        for j in range(i + 1, end + 1):
            c = close_vals[j]
            if c >= target_price or c <= stop_price:
                exit_j = j
                break
        exits.iloc[exit_j] = True

    return entries, exits