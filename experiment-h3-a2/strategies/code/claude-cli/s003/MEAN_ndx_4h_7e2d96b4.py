import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_down": (2, 6, "int"),
    "drop_atr": (0.5, 3.0, "float"),
    "atr_len": (5, 30, "int"),
    "ma_len": (30, 150, "int"),
    "max_hold": (5, 30, "int"),
}


def indicators(df, n_down, drop_atr, atr_len, ma_len, max_hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    # racha de barras bajistas consecutivas (solo usa cierres pasados)
    down_bar = (close < prev_close).astype(int)
    block_id = (down_bar != down_bar.shift()).cumsum()
    down_streak = down_bar.groupby(block_id).cumcount() + 1
    down_streak = down_streak.where(down_bar == 1, 0)

    # ATR causal
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()

    # media larga como filtro de régimen
    ma = close.rolling(ma_len, min_periods=ma_len).mean()

    # caída acumulada desde el cierre previo al inicio de la secuencia bajista
    cum_drop = close.shift(n_down) - close
    drop_atr_mult = cum_drop / atr

    # máximo de la primera barra de la secuencia bajista que terminaría en la barra actual
    seq_start_high = high.shift(n_down - 1)

    out = pd.DataFrame(index=df.index)
    out["down_streak"] = down_streak
    out["atr"] = atr
    out["ma"] = ma
    out["cum_drop"] = cum_drop
    out["drop_atr_mult"] = drop_atr_mult
    out["seq_start_high"] = seq_start_high
    return out


def generate_signals(df, n_down, drop_atr, atr_len, ma_len, max_hold):
    ind = indicators(df, n_down, drop_atr, atr_len, ma_len, max_hold)
    close = df["close"]

    raw_entry = (
        (ind["down_streak"] >= n_down)
        & (ind["drop_atr_mult"] > drop_atr)
        & (close > ind["ma"])
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    raw_entry_vals = raw_entry.values
    seq_start_high_vals = ind["seq_start_high"].values

    in_position = False
    entry_bar = -1
    target_price = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_bar
            if close_vals[i] > target_price or bars_held >= max_hold:
                exits.iloc[i] = True
                in_position = False
                continue  # no reabrir en la misma barra del cierre

        if (not in_position) and raw_entry_vals[i] and not np.isnan(seq_start_high_vals[i]):
            entries.iloc[i] = True
            in_position = True
            entry_bar = i
            target_price = seq_start_high_vals[i]

    return entries, exits