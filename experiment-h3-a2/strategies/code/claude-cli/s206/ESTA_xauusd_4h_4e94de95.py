import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_semana": (0, 4, "int"),
    "atr_n": (7, 21, "int"),
    "atr_ma_n": (20, 60, "int"),
    "ma_n": (10, 60, "int"),
    "hold_bars": (2, 8, "int"),
}


def indicators(df, dia_semana, atr_n, atr_ma_n, ma_n, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()
    atr_ma = atr.rolling(window=atr_ma_n, min_periods=atr_ma_n).mean()
    ma = close.rolling(window=ma_n, min_periods=ma_n).mean()

    dow = df.index.dayofweek
    is_target_day = pd.Series(dow == dia_semana, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_ma"] = atr_ma
    out["ma"] = ma
    out["dow"] = dow
    out["is_target_day"] = is_target_day
    out["vol_compressed"] = atr < atr_ma
    out["above_ma"] = close > ma

    return out


def generate_signals(df, dia_semana, atr_n, atr_ma_n, ma_n, hold_bars):
    ind = indicators(df, dia_semana, atr_n, atr_ma_n, ma_n, hold_bars)
    close = df["close"]
    low = df["low"]
    dow = ind["dow"]

    valid = ind["atr"].notna() & ind["atr_ma"].notna() & ind["ma"].notna()

    entries = (
        ind["is_target_day"]
        & ind["vol_compressed"]
        & ind["above_ma"]
        & valid
    )

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_positions = np.flatnonzero(entries.to_numpy())

    for pos in entry_positions:
        entry_low = low.iloc[pos]
        entry_dow = dow.iloc[pos]

        exit_pos = None
        for offset in range(1, hold_bars + 1):
            j = pos + offset
            if j >= n:
                exit_pos = n - 1 if n - 1 > pos else None
                break

            # No cruzar el cierre semanal: si el día de la barra actual
            # retrocede respecto al día de entrada (nueva semana), salir
            # en la barra anterior a este cruce.
            if dow.iloc[j] < entry_dow:
                exit_pos = j - 1 if j - 1 > pos else None
                break

            # Salida estructural: cierre por debajo del mínimo de entrada.
            if close.iloc[j] < entry_low:
                exit_pos = j
                break

            if offset == hold_bars:
                exit_pos = j
                break

        if exit_pos is not None and exit_pos > pos:
            exits.iloc[exit_pos] = True
        elif exit_pos is None and n - 1 > pos:
            exits.iloc[n - 1] = True

    return entries, exits