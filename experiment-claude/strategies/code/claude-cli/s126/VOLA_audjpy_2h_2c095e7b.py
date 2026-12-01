import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 40, "int"),
    "pct_ventana": (50, 300, "int"),
    "compresion_pct": (5.0, 30.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, atr_n, pct_ventana, compresion_pct, hold_max):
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

    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    def _pct_rank_last(arr):
        last = arr[-1]
        return (arr <= last).sum() / len(arr) * 100.0

    pct_rank = atr.rolling(pct_ventana, min_periods=pct_ventana).apply(
        _pct_rank_last, raw=True
    )

    # Canal de compresión formado por las atr_n barras PREVIAS a la actual
    # (shift(1) evita comparar el cierre contra su propio high/low).
    channel_high = high.rolling(atr_n, min_periods=atr_n).max().shift(1)
    channel_low = low.rolling(atr_n, min_periods=atr_n).min().shift(1)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["pct_rank"] = pct_rank
    out["channel_high"] = channel_high
    out["channel_low"] = channel_low
    return out


def generate_signals(df, atr_n, pct_ventana, compresion_pct, hold_max):
    ind = indicators(df, atr_n, pct_ventana, compresion_pct, hold_max)
    close = df["close"]

    regime_compressed = ind["pct_rank"] <= compresion_pct
    regime_expanded = ind["pct_rank"] >= (100.0 - compresion_pct)

    # La compresión debe haber estado vigente en la barra PREVIA a la ruptura.
    regime_compressed_prev = regime_compressed.shift(1).fillna(False)

    entry_raw = (regime_compressed_prev & (close > ind["channel_high"])).fillna(False)
    exit_channel = (close < ind["channel_low"]).fillna(False)
    exit_expansion_consumida = regime_expanded.fillna(False)
    exit_raw = (exit_channel | exit_expansion_consumida).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_vals = entry_raw.to_numpy()
    exit_vals = exit_raw.to_numpy()

    in_position = False
    bars_held = 0

    for i in range(n):
        if not in_position:
            if entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            if exit_vals[i] or bars_held >= hold_max:
                exits.iloc[i] = True
                in_position = False

    return entries, exits