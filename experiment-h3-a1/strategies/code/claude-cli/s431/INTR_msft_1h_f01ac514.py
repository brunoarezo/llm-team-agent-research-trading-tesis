import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_len": (5, 150, "int"),
    "gap_z": (-3.0, -0.25, "float"),
    "hold_bars": (1, 10, "int"),
}


def _compute_core(df, atr_len):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]

    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # ATR calculado solo sobre barras ya completas (excluye la barra actual
    # que es la que estamos evaluando para la entrada, evitando usar su
    # propio salto en la medida de volatilidad).
    atr = tr.rolling(window=atr_len, min_periods=atr_len).mean()
    atr_prior = atr.shift(1)

    gap = (open_ - prev_close) / atr_prior
    gap_low = np.minimum(open_, prev_close)

    day_id = pd.factorize(df.index.date)[0]
    pos = np.arange(len(df))
    pos_series = pd.Series(pos, index=df.index)
    day_start_pos = pos_series.groupby(day_id).transform("min")
    day_end_pos = pos_series.groupby(day_id).transform("max")

    is_first = pos == day_start_pos.values

    return {
        "prev_close": prev_close,
        "true_range": tr,
        "atr_prior": atr_prior,
        "gap": gap,
        "gap_low": gap_low,
        "is_first": pd.Series(is_first, index=df.index),
        "pos": pos_series,
        "day_start_pos": day_start_pos,
        "day_end_pos": day_end_pos,
    }


def indicators(df, atr_len, gap_z, hold_bars):
    core = _compute_core(df, atr_len)

    out = pd.DataFrame(index=df.index)
    out["prev_close"] = core["prev_close"]
    out["true_range"] = core["true_range"]
    out["atr_prior"] = core["atr_prior"]
    out["gap"] = core["gap"]
    out["gap_low"] = core["gap_low"]
    out["is_first_bar_of_session"] = core["is_first"].astype(float)
    out["gap_threshold"] = gap_z
    out["hold_bars_param"] = float(hold_bars)
    return out


def generate_signals(df, atr_len, gap_z, hold_bars):
    core = _compute_core(df, atr_len)

    gap = core["gap"]
    gap_low = core["gap_low"]
    is_first = core["is_first"]
    atr_prior = core["atr_prior"]
    pos = core["pos"]
    day_end_pos = core["day_end_pos"]

    close = df["close"]

    cond_entry = (
        is_first
        & atr_prior.notna()
        & (gap <= gap_z)
        & (close >= gap_low)
    )

    entries = cond_entry.fillna(False)

    entry_pos = pos[entries.values].values
    entry_day_end = day_end_pos[entries.values].values
    exit_pos = np.minimum(entry_pos + hold_bars, entry_day_end)

    exits = pd.Series(False, index=df.index)
    if len(exit_pos) > 0:
        exits.iloc[exit_pos] = True

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits