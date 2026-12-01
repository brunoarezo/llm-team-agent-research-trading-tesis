import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "drop_mult": (0.1, 2.0, "float"),
    "hold_bars": (1, 15, "int"),
}


def indicators(df, atr_n, drop_mult, hold_bars):
    open_ = df["open"]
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

    # ATR calculado con barras previas, y desplazado una barra extra para que
    # la barra de entrada nunca use su propio rango en el umbral.
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    atr_prev = atr.shift(1)

    bar_return = (close - open_) / open_
    gap_threshold = drop_mult * atr_prev / close

    # Primera barra de cada semana calendario: proxy robusto del "arranque
    # semanal" (reapertura tras el hueco de fin de semana), sin depender de
    # que la etiqueta de día coincida exactamente con "lunes" según el huso
    # horario de los datos.
    iso = df.index.isocalendar()
    week_id = iso["year"].astype(np.int64) * 100 + iso["week"].astype(np.int64)
    is_week_start = week_id.ne(week_id.shift(1))
    if len(is_week_start) > 0:
        is_week_start.iloc[0] = True

    out = pd.DataFrame(index=df.index)
    out["bar_return"] = bar_return
    out["atr_prev"] = atr_prev
    out["gap_threshold"] = gap_threshold
    out["is_week_start"] = is_week_start.astype(float)
    return out


def generate_signals(df, atr_n, drop_mult, hold_bars):
    ind = indicators(df, atr_n, drop_mult, hold_bars)

    open_ = df["open"]
    close = df["close"]
    n = len(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    is_week_start = ind["is_week_start"].astype(bool)
    bearish_gap = (
        (ind["bar_return"] < 0)
        & (ind["bar_return"].abs() > ind["gap_threshold"])
        & ind["atr_prev"].notna()
    )
    signal_mask = (is_week_start & bearish_gap).to_numpy()
    signal_positions = np.where(signal_mask)[0]

    close_vals = close.to_numpy()
    open_vals = open_.to_numpy()

    for i in signal_positions:
        entries.iloc[i] = True
        entry_open = open_vals[i]
        hold_end = min(i + hold_bars, n - 1)
        exit_i = hold_end
        for j in range(i + 1, hold_end + 1):
            if close_vals[j] > entry_open:
                exit_i = j
                break
        exits.iloc[exit_i] = True

    return entries, exits