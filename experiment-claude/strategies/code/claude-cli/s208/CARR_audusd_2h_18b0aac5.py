import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_devengo": (0, 22, "int"),
    "ma_n": (10, 60, "int"),
    "lookback": (5, 40, "int"),
    "umbral_dd": (0.3, 3.0, "float"),
    "hold_bars": (1, 15, "int"),
}

_ATR_N = 14


def _compute_base(df, hora_devengo, ma_n, lookback, umbral_dd):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    ma = close.rolling(ma_n, min_periods=ma_n).mean()

    roll_max = close.rolling(lookback, min_periods=lookback).max()
    drawdown = roll_max - close

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(_ATR_N, min_periods=_ATR_N).mean()

    target_hour = (int(hora_devengo) // 2) * 2 % 24
    en_tramo_devengo = pd.Series(df.index.hour == target_hour, index=df.index)

    return ma, drawdown, atr, en_tramo_devengo


def indicators(df, hora_devengo, ma_n, lookback, umbral_dd, hold_bars):
    ma, drawdown, atr, en_tramo_devengo = _compute_base(
        df, hora_devengo, ma_n, lookback, umbral_dd
    )
    atr_safe = atr.replace(0.0, np.nan)
    dd_ratio = drawdown / atr_safe

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["atr"] = atr
    out["drawdown"] = drawdown
    out["dd_ratio"] = dd_ratio
    out["en_tramo_devengo"] = en_tramo_devengo.astype(int)
    out["estructura_ok"] = (df["close"] > ma).astype(int)
    out["hold_bars_ref"] = float(hold_bars)
    return out


def generate_signals(df, hora_devengo, ma_n, lookback, umbral_dd, hold_bars):
    ma, drawdown, atr, en_tramo_devengo = _compute_base(
        df, hora_devengo, ma_n, lookback, umbral_dd
    )
    close = df["close"]

    estructura_ok = close > ma
    retroceso_ok = drawdown < (umbral_dd * atr)

    entrada_valida = (
        en_tramo_devengo
        & estructura_ok
        & retroceso_ok
        & ma.notna()
        & atr.notna()
        & drawdown.notna()
    ).to_numpy()

    estructura_ok_arr = estructura_ok.to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            perdio_media = not estructura_ok_arr[i]
            cumplio_plazo = bars_in_trade >= hold_bars
            if perdio_media or cumplio_plazo:
                exits[i] = True
                in_position = False
                bars_in_trade = 0
        else:
            if entrada_valida[i]:
                entries[i] = True
                in_position = True
                bars_in_trade = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s