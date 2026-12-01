import pandas as pd

PARAM_SPACE = {
    "entry_hour": (3, 8, "int"),
    "exit_hour": (8, 12, "int"),
    "asia_win": (3, 12, "int"),
    "calm_k": (0.5, 2.5, "float"),
    "vol_pct": (70.0, 98.0, "float"),
}


def _atr(df, period=20):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(period, min_periods=period).mean()
    return atr


def indicators(df, entry_hour, exit_hour, asia_win, calm_k, vol_pct):
    atr20 = _atr(df, 20)
    asia_high = df["high"].rolling(asia_win, min_periods=asia_win).max()
    asia_low = df["low"].rolling(asia_win, min_periods=asia_win).min()
    asia_range = asia_high - asia_low
    calm_threshold = calm_k * atr20
    atr_pctile = atr20.rolling(500, min_periods=50).rank(pct=True)

    out = pd.DataFrame(index=df.index)
    out["atr20"] = atr20
    out["asia_range"] = asia_range
    out["calm_threshold"] = calm_threshold
    out["atr_pctile"] = atr_pctile
    out["hour"] = df.index.hour
    return out


def generate_signals(df, entry_hour, exit_hour, asia_win, calm_k, vol_pct):
    ind = indicators(df, entry_hour, exit_hour, asia_win, calm_k, vol_pct)

    hour = pd.Series(df.index.hour, index=df.index)
    is_calm = ind["asia_range"] < ind["calm_threshold"]
    vol_ok = ind["atr_pctile"] <= (vol_pct / 100.0)

    entries = (hour == entry_hour) & is_calm & vol_ok
    exits = (hour == exit_hour)

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits