import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_inicio": (10, 22, "int"),
    "ventana_horas": (2, 9, "int"),
    "umbral_atr": (0.5, 2.5, "float"),
    "atr_len": (10, 100, "int"),
    "hold_bars": (2, 20, "int"),
}


def _atr(df, atr_len):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()
    return atr


def indicators(df, hora_inicio, ventana_horas, umbral_atr, atr_len, hold_bars):
    idx = df.index
    is_friday = idx.dayofweek == 4
    hour = idx.hour
    hora_fin = (hora_inicio + ventana_horas) % 24
    if hora_fin > hora_inicio:
        in_window = (hour >= hora_inicio) & (hour < hora_fin)
    else:
        in_window = (hour >= hora_inicio) | (hour < hora_fin)
    in_window = pd.Series(in_window, index=idx)
    is_friday = pd.Series(is_friday, index=idx)

    atr = _atr(df, atr_len)
    bar_return = df["close"] / df["open"] - 1.0
    atr_frac = atr / df["close"]
    threshold = -umbral_atr * atr_frac

    rejection = df["close"] > df["low"]

    out = pd.DataFrame(index=idx)
    out["is_friday_window"] = (is_friday & in_window).astype(float)
    out["bar_return"] = bar_return
    out["atr"] = atr
    out["atr_frac"] = atr_frac
    out["threshold"] = threshold
    out["rejection"] = rejection.astype(float)
    out["signal_raw"] = (bar_return <= threshold).astype(float)
    return out


def generate_signals(df, hora_inicio, ventana_horas, umbral_atr, atr_len, hold_bars):
    ind = indicators(df, hora_inicio, ventana_horas, umbral_atr, atr_len, hold_bars)

    valid = ind["atr"].notna()
    in_window = ind["is_friday_window"] > 0
    drop_cond = ind["bar_return"] <= ind["threshold"]
    rejection_ok = ind["rejection"] > 0

    signal_bar = in_window & drop_cond & rejection_ok & valid

    entries = signal_bar.shift(1).fillna(False).astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    signal_open = df["open"]
    close = df["close"]

    entry_positions = np.flatnonzero(entries.to_numpy())
    for pos in entry_positions:
        signal_pos = pos - 1
        if signal_pos < 0:
            continue
        sig_open = signal_open.iloc[signal_pos]
        exit_by_time = min(pos + hold_bars, n - 1)

        exit_pos = None
        for j in range(pos, exit_by_time + 1):
            if close.iloc[j] > sig_open:
                exit_pos = j
                break
        if exit_pos is None:
            exit_pos = exit_by_time

        exits.iloc[exit_pos] = True

    return entries, exits