import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_inicio": (8, 20, "int"),
    "k_rango": (0.3, 2.5, "float"),
    "atr_len": (10, 200, "int"),
    "hold_bars": (1, 8, "int"),
}


def _first_session_bar_flag(df, hora_inicio):
    """Marca con 1.0 la primera barra de cada dia de calendario cuya hora
    de inicio (segun el indice) es >= hora_inicio. Solo usa informacion
    presente en el propio timestamp de la barra, no datos futuros."""
    day = df.index.normalize()
    hour = df.index.hour
    mask = pd.Series(hour >= hora_inicio, index=df.index)
    cum_in_day = mask.groupby(day).cumsum()
    first_flag = mask & (cum_in_day == 1)
    return first_flag.astype(float)


def indicators(df, hora_inicio, k_rango, atr_len, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # ATR calculado solo con barras ANTERIORES a la actual (shift(1) extra).
    atr = tr.rolling(atr_len, min_periods=atr_len).mean().shift(1)

    bar_range = high - low
    bar_return = close - open_
    range_threshold = k_rango * atr
    first_session_bar = _first_session_bar_flag(df, hora_inicio)

    out = pd.DataFrame(
        {
            "atr": atr,
            "bar_range": bar_range,
            "bar_return": bar_return,
            "range_threshold": range_threshold,
            "first_session_bar": first_session_bar,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_inicio, k_rango, atr_len, hold_bars):
    ind = indicators(df, hora_inicio, k_rango, atr_len, hold_bars)

    candidate_entry = (
        (ind["first_session_bar"] > 0.5)
        & (ind["bar_return"] > 0)
        & (ind["bar_range"] > ind["range_threshold"])
        & ind["atr"].notna()
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_positions = np.where(candidate_entry.values)[0]
    low_vals = df["low"].values
    close_vals = df["close"].values
    day_vals = df.index.normalize().values

    for i in entry_positions:
        entries.iloc[i] = True
        entry_low = low_vals[i]
        entry_day = day_vals[i]
        target_pos = i + hold_bars

        exit_pos = None
        j = i + 1
        while j < n and day_vals[j] == entry_day:
            if close_vals[j] < entry_low:
                exit_pos = j
                break
            if j >= target_pos:
                exit_pos = j
                break
            j += 1

        if exit_pos is None:
            # Se agoto el dia de calendario antes de cumplir hold_bars o
            # la invalidacion: salir en la ultima barra cerrada del dia.
            last_pos = j - 1
            if last_pos <= i:
                last_pos = i
            exit_pos = last_pos

        exits.iloc[exit_pos] = True

    return entries, exits