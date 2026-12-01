import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_slow": (30, 120, "int"),
    "n_break": (10, 60, "int"),
    "atr_len": (7, 30, "int"),
    "pct_comp": (20.0, 60.0, "float"),
    "exp_mult": (1.5, 4.0, "float"),
}


def indicators(df, n_slow, n_break, atr_len, pct_comp, exp_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_slow = close.rolling(n_slow).mean()

    prior_high = close.shift(1).rolling(n_break).max()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_len).mean()

    atr_prev = atr.shift(1)

    comp_threshold = atr_prev.rolling(250, min_periods=50).quantile(pct_comp / 100.0)

    out = pd.DataFrame(index=df.index)
    out["sma_slow"] = sma_slow
    out["prior_high"] = prior_high
    out["atr"] = atr
    out["atr_prev"] = atr_prev
    out["comp_threshold"] = comp_threshold
    out["exp_mult"] = exp_mult
    return out


def generate_signals(df, n_slow, n_break, atr_len, pct_comp, exp_mult):
    close = df["close"]
    ind = indicators(df, n_slow, n_break, atr_len, pct_comp, exp_mult)

    sma_slow = ind["sma_slow"]
    prior_high = ind["prior_high"]
    atr = ind["atr"]
    atr_prev = ind["atr_prev"]
    comp_threshold = ind["comp_threshold"]

    valid = sma_slow.notna() & prior_high.notna() & atr_prev.notna() & comp_threshold.notna()

    compressed = atr_prev < comp_threshold
    breakout = (close > sma_slow) & (close > prior_high)

    entries = (breakout & compressed & valid).fillna(False)

    # ATR vigente en el momento de entrada, propagado hacia adelante hasta
    # la próxima entrada (sin usar información futura: solo valores pasados
    # o de la barra actual ya cerrada).
    entry_atr = atr.where(entries)
    entry_atr_ffill = entry_atr.ffill()

    exit_trend = close < sma_slow
    exit_expansion = (atr > exp_mult * entry_atr_ffill) & entry_atr_ffill.notna()

    exits = (exit_trend | exit_expansion).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits