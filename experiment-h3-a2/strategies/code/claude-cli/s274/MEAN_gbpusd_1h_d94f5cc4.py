import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_seq": (3, 6, "int"),
    "n_atr": (7, 30, "int"),
    "k_atr": (0.3, 2.0, "float"),
    "vol_ratio": (0.5, 1.0, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, n_seq, n_atr, k_atr, vol_ratio, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    prev_close = close.shift(1)
    down_close = close < prev_close

    # número de cierres bajistas consecutivos hasta la barra actual (incluida)
    streak = down_close.groupby((~down_close).cumsum()).cumcount() + 1
    streak = streak.where(down_close, 0).astype(float)

    # retorno acumulado desde el inicio de la secuencia actual hasta el cierre actual
    close_n_seq_ago = close.shift(n_seq)
    seq_return = (close / close_n_seq_ago) - 1.0

    # ATR de n_atr barras (uso de datos ya cerrados, sin adelantar)
    prev_close_full = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close_full).abs(),
        (low - prev_close_full).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(n_atr, min_periods=n_atr).mean()

    # volumen (tics) medio de las n_seq barras de la secuencia y volumen de la última barra
    vol_seq_mean = volume.rolling(n_seq, min_periods=n_seq).mean()
    last_bar_volume = volume
    vol_exhaustion_ratio = last_bar_volume / vol_seq_mean

    # máximo de la primera barra de la secuencia de n_seq barras (barra de referencia para salida)
    first_bar_high = high.shift(n_seq - 1)

    out = pd.DataFrame(index=df.index)
    out["streak"] = streak
    out["seq_return"] = seq_return
    out["atr"] = atr
    out["seq_return_atr"] = seq_return / atr.replace(0, np.nan)
    out["vol_seq_mean"] = vol_seq_mean
    out["vol_exhaustion_ratio"] = vol_exhaustion_ratio
    out["first_bar_high"] = first_bar_high

    return out


def generate_signals(df, n_seq, n_atr, k_atr, vol_ratio, hold_max):
    close = df["close"]
    ind = indicators(df, n_seq, n_atr, k_atr, vol_ratio, hold_max)

    has_full_streak = ind["streak"] >= n_seq
    strong_move = ind["seq_return_atr"] <= -k_atr
    exhausted = ind["vol_exhaustion_ratio"] < vol_ratio

    entry_condition = (
        has_full_streak
        & strong_move
        & exhausted
        & ind["atr"].notna()
        & ind["vol_seq_mean"].notna()
        & ind["first_bar_high"].notna()
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entry_condition.to_numpy())
    first_bar_high_arr = ind["first_bar_high"].to_numpy()
    close_arr = close.to_numpy()

    in_position = False
    position_end_idx = -1
    target_high = np.nan

    entry_ptr = 0
    for i in range(n):
        if not in_position:
            # ¿hay una entrada válida en esta barra que no esté ya cubierta por una posición previa?
            if entry_ptr < len(entry_idx) and entry_idx[entry_ptr] == i:
                entries.iloc[i] = True
                in_position = True
                target_high = first_bar_high_arr[i]
                position_end_idx = min(i + hold_max, n - 1)
                entry_ptr += 1
            else:
                if entry_ptr < len(entry_idx) and entry_idx[entry_ptr] < i:
                    entry_ptr += 1
        else:
            recovered = close_arr[i] > target_high
            timed_out = i >= position_end_idx
            if recovered or timed_out:
                exits.iloc[i] = True
                in_position = False
            # avanzar el puntero de entradas pasadas mientras estamos en posición
            while entry_ptr < len(entry_idx) and entry_idx[entry_ptr] <= i:
                entry_ptr += 1

    return entries, exits