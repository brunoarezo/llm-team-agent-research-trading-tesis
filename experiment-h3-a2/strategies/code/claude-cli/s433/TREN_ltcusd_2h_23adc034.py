import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ema_fast": (5, 40, "int"),
    "ema_slow": (50, 180, "int"),
    "vol_win": (30, 168, "int"),
    "vol_mult": (1.1, 2.5, "float"),
    "dry_bars": (2, 6, "int"),
}


def indicators(df, ema_fast, ema_slow, vol_win, vol_mult, dry_bars):
    close = df["close"]
    volume = df["volume"]

    ema_fast_s = close.ewm(span=ema_fast, adjust=False).mean()
    ema_slow_s = close.ewm(span=ema_slow, adjust=False).mean()

    vmed = volume.rolling(vol_win, min_periods=vol_win).median()

    trend_up = (close > ema_slow_s) & (ema_fast_s > ema_slow_s)
    wide_tape = volume > (vol_mult * vmed)
    below_vmed = volume < vmed
    dry_run = below_vmed.rolling(dry_bars, min_periods=dry_bars).sum()

    out = pd.DataFrame(index=df.index)
    out["ema_fast"] = ema_fast_s
    out["ema_slow"] = ema_slow_s
    out["vmed"] = vmed
    out["trend_up"] = trend_up.astype(float)
    out["wide_tape"] = wide_tape.astype(float)
    out["below_vmed"] = below_vmed.astype(float)
    out["dry_run_count"] = dry_run
    return out


def generate_signals(df, ema_fast, ema_slow, vol_win, vol_mult, dry_bars):
    ind = indicators(df, ema_fast, ema_slow, vol_win, vol_mult, dry_bars)

    close = df["close"]

    trend_up = ind["trend_up"] > 0.5
    wide_tape = ind["wide_tape"] > 0.5

    entries = (trend_up & wide_tape).fillna(False)

    exit_fast = (close < ind["ema_fast"]).fillna(False)
    exit_dry = (ind["dry_run_count"] >= dry_bars).fillna(False)

    exits = (exit_fast | exit_dry).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits