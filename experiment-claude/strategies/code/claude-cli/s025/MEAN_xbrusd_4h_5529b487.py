import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_seq": (2, 6, "int"),
    "n_atr": (5, 30, "int"),
    "k_contrac": (0.5, 1.5, "float"),
    "k_caida": (0.5, 3.0, "float"),
    "max_barras": (3, 20, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, n_seq, n_atr, k_contrac, k_caida, max_barras):
    close = df["close"]

    tr = _true_range(df)
    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean()

    down = (close < close.shift(1)).astype(int)
    # racha de cierres descendentes consecutivos que termina en la barra actual
    seq_len = down.groupby((down == 0).cumsum()).cumsum()

    # caída acumulada de la secuencia: close al inicio de la racha - close actual
    seq_start_close = close.shift(n_seq)
    caida_seq = seq_start_close - close

    ma = close.rolling(window=n_atr, min_periods=n_atr).mean()

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr"] = atr
    out["seq_len"] = seq_len
    out["caida_seq"] = caida_seq
    out["ma"] = ma
    out["contrac_ratio"] = tr / atr
    out["caida_ratio"] = caida_seq / atr
    return out


def generate_signals(df, n_seq, n_atr, k_contrac, k_caida, max_barras):
    close = df["close"]
    n = len(df)

    ind = indicators(df, n_seq, n_atr, k_contrac, k_caida, max_barras)
    atr = ind["atr"]
    seq_len = ind["seq_len"]
    tr = ind["tr"]
    ma = ind["ma"]
    caida_seq = ind["caida_seq"]

    valid = atr.notna() & ma.notna() & caida_seq.notna()

    cond_seq = seq_len >= n_seq
    cond_contrac = tr < (k_contrac * atr)
    cond_caida = caida_seq > (k_caida * atr)

    entries = valid & cond_seq & cond_contrac & cond_caida

    # mínimo de la secuencia de entrada: mínimo de low en las últimas n_seq+1 barras
    # (la barra de inicio de la racha hasta la barra actual)
    seq_min_low = df["low"].rolling(window=n_seq + 1, min_periods=n_seq + 1).min()

    entries = entries.fillna(False)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_seq_min = np.nan

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    ma_arr = ma.to_numpy()
    seq_min_arr = seq_min_low.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            exit_signal = False

            if not np.isnan(ma_arr[i]) and close_arr[i] > ma_arr[i]:
                exit_signal = True

            if not np.isnan(entry_seq_min) and close_arr[i] < entry_seq_min:
                exit_signal = True

            if bars_held >= max_barras:
                exit_signal = True

            if exit_signal:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                entry_seq_min = np.nan
            continue

        if entries_arr[i]:
            in_position = True
            entry_idx = i
            entry_seq_min = seq_min_arr[i]

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits