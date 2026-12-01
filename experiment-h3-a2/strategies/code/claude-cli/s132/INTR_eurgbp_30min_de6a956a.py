import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k": (2, 10, "int"),
    "atr_n": (5, 30, "int"),
    "thr": (0.2, 2.0, "float"),
    "hold_bars": (2, 12, "int"),
}


def indicators(df, k, atr_n, thr, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    atr_prev = atr.shift(1)  # ATR calculado solo con barras ya cerradas

    # Barra de fijación: la que cubre 15:30-16:00 (hora de referencia del índice)
    is_fixing_bar = pd.Series(
        (df.index.hour == 15) & (df.index.minute == 30), index=df.index
    )

    close_before_fixing = close.shift(1)      # cierre de la barra fixing-1
    close_before_move = close.shift(k + 1)    # cierre de la barra fixing-(k+1)

    cumret_k = close_before_fixing / close_before_move - 1.0
    threshold_level = -thr * atr_prev

    cond_fixing = is_fixing_bar & (cumret_k < threshold_level)

    # Nivel de referencia (cierre previo al tramo de fijación) propagado hacia
    # adelante desde la barra de fijación hasta que aparezca uno nuevo.
    reference_close = close_before_move.where(is_fixing_bar).ffill()

    is_entry_bar = cond_fixing.shift(1).fillna(False)

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr"] = atr
    out["atr_prev"] = atr_prev
    out["cumret_k"] = cumret_k
    out["threshold_level"] = threshold_level
    out["reference_close"] = reference_close
    out["is_fixing_bar"] = is_fixing_bar
    out["cond_fixing"] = cond_fixing
    out["is_entry_bar"] = is_entry_bar
    return out


def generate_signals(df, k, atr_n, thr, hold_bars):
    ind = indicators(df, k, atr_n, thr, hold_bars)
    close_vals = df["close"].to_numpy()
    ref_vals = ind["reference_close"].to_numpy()
    n = len(df)

    entries = ind["is_entry_bar"].fillna(False).astype(bool)
    exits = pd.Series(False, index=df.index)

    entry_positions = np.flatnonzero(entries.to_numpy())

    for entry_pos in entry_positions:
        last_pos = min(entry_pos + hold_bars, n - 1)
        ref_level = ref_vals[entry_pos]
        exit_pos = last_pos

        if not np.isnan(ref_level):
            for pos in range(entry_pos + 1, last_pos + 1):
                if close_vals[pos] >= ref_level:
                    exit_pos = pos
                    break

        exits.iloc[exit_pos] = True

    return entries, exits