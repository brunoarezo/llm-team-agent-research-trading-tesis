import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_fast": (10, 40, "int"),
    "ma_slow": (40, 100, "int"),
    "atr_len": (7, 28, "int"),
    "disp_atr": (0.3, 2.5, "float"),
    "struct_bars": (3, 15, "int"),
}


def indicators(df, ma_fast, ma_slow, atr_len, disp_atr, struct_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_fast = close.rolling(ma_fast).mean()
    sma_slow = close.rolling(ma_slow).mean()

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(atr_len).mean()

    disp = (sma_fast - close) / atr

    min_recent = low.rolling(struct_bars).min()
    min_prior = low.shift(struct_bars).rolling(struct_bars).min()

    trend_up = sma_fast > sma_slow
    struct_intact = min_recent > min_prior

    out = pd.DataFrame(index=df.index)
    out["sma_fast"] = sma_fast
    out["sma_slow"] = sma_slow
    out["atr"] = atr
    out["disp"] = disp
    out["min_recent"] = min_recent
    out["min_prior"] = min_prior
    out["trend_up"] = trend_up
    out["struct_intact"] = struct_intact
    return out


def generate_signals(df, ma_fast, ma_slow, atr_len, disp_atr, struct_bars):
    ind = indicators(df, ma_fast, ma_slow, atr_len, disp_atr, struct_bars)
    close = df["close"]

    trend_up = ind["trend_up"].fillna(False)
    struct_intact = ind["struct_intact"].fillna(False)
    disp = ind["disp"]

    setup = trend_up & struct_intact & (disp > disp_atr)
    setup = setup.fillna(False)

    entries = setup.shift(1).fillna(False).astype(bool)

    exit_above_fast = (close > ind["sma_fast"]).fillna(False)
    trend_break = (ind["sma_fast"] < ind["sma_slow"]).fillna(False)

    exits = (exit_above_fast | trend_break).fillna(False).astype(bool)

    entries = entries.reindex(df.index, fill_value=False).astype(bool)
    exits = exits.reindex(df.index, fill_value=False).astype(bool)

    return entries, exits