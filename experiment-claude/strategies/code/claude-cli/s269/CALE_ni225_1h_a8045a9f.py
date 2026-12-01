import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (18, 23, "int"),
    "n_calma": (4, 12, "int"),
    "n_ref": (48, 168, "int"),
    "k_calma": (0.5, 1.5, "float"),
    "hold_bars": (6, 14, "int"),
}


def _atr(df, n):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


def indicators(df, hora_entrada, n_calma, n_ref, k_calma, hold_bars):
    atr_calma = _atr(df, n_calma).shift(1)
    atr_ref = _atr(df, n_ref).shift(1)
    ratio_calma = atr_calma / atr_ref

    hora = df.index.hour
    en_ventana_hora = pd.Series(hora == hora_entrada, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["atr_calma"] = atr_calma
    out["atr_ref"] = atr_ref
    out["ratio_calma"] = ratio_calma
    out["en_ventana_hora"] = en_ventana_hora.astype(float)
    return out


def generate_signals(df, hora_entrada, n_calma, n_ref, k_calma, hold_bars):
    ind = indicators(df, hora_entrada, n_calma, n_ref, k_calma, hold_bars)

    condicion_calma = ind["ratio_calma"] < k_calma
    en_hora = ind["en_ventana_hora"] > 0.5

    entries = (en_hora & condicion_calma).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close = df["close"].to_numpy()
    atr_calma_arr = ind["atr_calma"].to_numpy()

    for i in entry_idx:
        entry_close = close[i]
        stop_level = entry_close - k_calma * 0.0 + 0.0  # placeholder overwritten below
        atr_at_entry = atr_calma_arr[i]
        if np.isnan(atr_at_entry):
            stop_level = -np.inf
        else:
            stop_level = entry_close - k_calma * atr_at_entry

        target_i = i + hold_bars
        exit_i = None
        j = i + 1
        limit = min(target_i, n - 1)
        while j <= limit:
            if close[j] < stop_level:
                exit_i = j
                break
            j += 1
        if exit_i is None:
            exit_i = min(target_i, n - 1)
        exits.iloc[exit_i] = True

    return entries, exits