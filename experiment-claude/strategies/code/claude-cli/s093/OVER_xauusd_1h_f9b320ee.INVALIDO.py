import pandas as pd
import numpy as np

PARAM_SPACE = {
    "gap_atr": (0.3, 2.5, "float"),
    "atr_n": (5, 30, "int"),
    "hold_bars": (4, 16, "int"),
    "stop_atr": (1.0, 4.0, "float"),
}


def indicators(df, gap_atr, atr_n, hold_bars, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)

    # True range / ATR, calculado solo con datos hasta la barra actual
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    # ATR "medido al cierre de la semana previa": el valor conocido en la
    # barra anterior a la actual (no incluye el TR de la propia barra de
    # reapertura, que ya refleja el hueco).
    atr_prev = atr.shift(1)

    # Hueco temporal entre barras consecutivas: identifica la barra de
    # reapertura tras el cierre de fin de semana (hueco >20h en el índice).
    time_diff_hours = df.index.to_series().diff().dt.total_seconds() / 3600.0
    is_new_week = (time_diff_hours > 20.0).fillna(False)

    # Tamaño del hueco bajista respecto al cierre de la semana previa,
    # expresado en unidades de ATR.
    gap_price = prev_close - open_
    gap_in_atr = gap_price / atr_prev.replace(0.0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr"] = atr
    out["atr_prev"] = atr_prev
    out["time_diff_hours"] = time_diff_hours
    out["is_new_week"] = is_new_week.astype(float)
    out["prev_week_close"] = prev_close
    out["gap_price"] = gap_price
    out["gap_in_atr"] = gap_in_atr
    return out


def generate_signals(df, gap_atr, atr_n, hold_bars, stop_atr):
    ind = indicators(df, gap_atr, atr_n, hold_bars, stop_atr)

    is_new_week = ind["is_new_week"] > 0.5
    gap_in_atr = ind["gap_in_atr"]
    atr_prev = ind["atr_prev"]
    prev_week_close = ind["prev_week_close"]

    candidate = (
        is_new_week
        & gap_in_atr.notna()
        & (gap_in_atr >= gap_atr)
        & atr_prev.notna()
        & (atr_prev > 0.0)
    )

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)
    entries.loc[candidate] = True

    close_vals = df["close"].to_numpy()
    low_vals = df["low"].to_numpy()
    n = len(df)

    entry_positions = np.where(candidate.to_numpy())[0]

    for pos in entry_positions:
        entry_price = close_vals[pos]
        atr_val = atr_prev.iloc[pos]
        target_close = prev_week_close.iloc[pos]
        stop_price = entry_price - stop_atr * atr_val

        end_pos = min(pos + hold_bars, n - 1)
        exit_pos = None
        for j in range(pos + 1, end_pos + 1):
            if low_vals[j] <= stop_price:
                exit_pos = j
                break
            if close_vals[j] >= target_close:
                exit_pos = j
                break
        if exit_pos is None:
            exit_pos = end_pos

        if exit_pos > pos:
            exits.iloc[exit_pos] = True

    return entries, exits