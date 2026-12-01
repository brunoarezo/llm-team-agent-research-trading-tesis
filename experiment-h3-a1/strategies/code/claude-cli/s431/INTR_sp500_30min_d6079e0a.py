import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "imb_atr": (0.2, 1.6, "float"),
    "atr_len": (10, 150, "int"),
    "hold_bars": (1, 6, "int"),
}


def _atr(df, atr_len):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(atr_len, min_periods=atr_len).mean()


def indicators(df, imb_atr, atr_len, hold_bars):
    atr = _atr(df, atr_len)

    bar_ret = df["close"] - df["open"]
    imb_score = bar_ret / atr.replace(0, np.nan)

    hour = df.index.hour
    minute = df.index.minute
    dow = df.index.dayofweek

    # barra de 30min que termina en 16:00 ET (asumiendo índice ya en ET)
    is_close_bar = (hour == 15) & (minute == 30) & (dow < 5)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["bar_ret"] = bar_ret
    out["imb_score"] = imb_score
    out["is_close_bar"] = is_close_bar.astype(float)
    return out


def generate_signals(df, imb_atr, atr_len, hold_bars):
    ind = indicators(df, imb_atr, atr_len, hold_bars)

    is_close_bar = ind["is_close_bar"] > 0.5
    sell_imbalance = ind["imb_score"] <= -imb_atr

    entries = (is_close_bar & sell_imbalance).fillna(False)

    n = len(df)
    dow = df.index.dayofweek
    entry_idx = np.flatnonzero(entries.to_numpy())

    exits = pd.Series(False, index=df.index)

    for i in entry_idx:
        exit_i = i + hold_bars
        # no mantener más allá del cierre semanal: si cambia la semana
        # (viernes -> lunes) antes de completar hold_bars, salir en la
        # última barra disponible antes de ese salto
        limit_i = i
        for j in range(i + 1, min(exit_i, n - 1) + 1):
            if dow[j] < dow[j - 1]:
                limit_i = j - 1
                break
            limit_i = j

        final_i = min(exit_i, limit_i, n - 1)
        if final_i < i:
            final_i = i
        if final_i < n:
            exits.iloc[final_i] = True

    entries = entries.reindex(df.index).fillna(False).astype(bool)
    exits = exits.reindex(df.index).fillna(False).astype(bool)

    return entries, exits