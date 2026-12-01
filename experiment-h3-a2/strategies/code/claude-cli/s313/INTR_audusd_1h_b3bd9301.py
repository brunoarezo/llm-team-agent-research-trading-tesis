import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_inicio": (18, 23, "int"),
    "ventana_horas": (2, 6, "int"),
    "ref_bars": (3, 12, "int"),
    "hold_bars": (2, 10, "int"),
    "take_profit": (0.15, 0.80, "float"),
}


def indicators(df, hora_inicio, ventana_horas, ref_bars, hold_bars, take_profit):
    close = df["close"]

    hour = df.index.hour
    hour = pd.Series(hour, index=df.index)

    hora_fin = (hora_inicio + ventana_horas) % 24
    if hora_inicio < hora_fin:
        in_window = (hour >= hora_inicio) & (hour < hora_fin)
    else:
        in_window = (hour >= hora_inicio) | (hour < hora_fin)

    ref_return = close.pct_change(ref_bars).shift(1)

    out = pd.DataFrame(index=df.index)
    out["hour"] = hour
    out["in_window"] = in_window.astype(float)
    out["ref_return"] = ref_return

    return out


def generate_signals(df, hora_inicio, ventana_horas, ref_bars, hold_bars, take_profit):
    close = df["close"]

    ind = indicators(df, hora_inicio, ventana_horas, ref_bars, hold_bars, take_profit)
    in_window = ind["in_window"].astype(bool)
    ref_return = ind["ref_return"]

    weak_close = ref_return < 0.0

    first_in_window = in_window & (~in_window.shift(1, fill_value=False))

    entries = (first_in_window & weak_close).fillna(False)
    entries = pd.Series(entries.to_numpy(copy=True), index=df.index)

    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    n = len(df)

    for i in entry_idx:
        entry_price = close.iloc[i]
        exit_pos = min(i + hold_bars, n - 1)

        j = i + 1
        limit = min(i + hold_bars, n - 1)
        while j <= limit:
            ret = (close.iloc[j] / entry_price) - 1.0
            if ret > take_profit / 100.0:
                exit_pos = j
                break
            j += 1

        exits.iloc[exit_pos] = True

    return entries, exits