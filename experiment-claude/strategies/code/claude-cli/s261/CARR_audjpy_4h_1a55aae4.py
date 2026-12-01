import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_n": (10, 60, "int"),
    "vol_mult": (1.2, 3.0, "float"),
    "vol_n": (15, 45, "int"),
    "hold_bars": (1, 3, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, trend_n, vol_mult, vol_n, hold_bars):
    close = df["close"]

    sma_trend = close.rolling(trend_n, min_periods=trend_n).mean()

    tr = _true_range(df)
    atr = tr.rolling(vol_n, min_periods=vol_n).mean()

    above_trend = close > sma_trend
    vol_ok = tr <= (vol_mult * atr)

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["true_range"] = tr
    out["atr"] = atr
    out["above_trend"] = above_trend.astype(float)
    out["vol_ok"] = vol_ok.astype(float)
    return out


def generate_signals(df, trend_n, vol_mult, vol_n, hold_bars):
    close = df["close"]

    ind = indicators(df, trend_n, vol_mult, vol_n, hold_bars)
    sma_trend = ind["sma_trend"]

    # Condiciones evaluadas con la barra PREVIA ya cerrada (shift(1)),
    # la señal se aplica al inicio de la barra actual (la del rollover).
    prev_above_trend = ind["above_trend"].shift(1).fillna(0).astype(bool)
    prev_vol_ok = ind["vol_ok"].shift(1).fillna(0).astype(bool)

    entries = prev_above_trend & prev_vol_ok
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = close.to_numpy()
    sma_vals = sma_trend.to_numpy()

    for i in entry_idx:
        target = i + hold_bars
        exit_pos = None
        # Busca la primera barra, a partir de la entrada, en que el cierre
        # caiga por debajo de la media (usando solo info disponible hasta esa barra)
        j = i + 1
        while j < n and j <= target:
            if not np.isnan(sma_vals[j]) and close_vals[j] < sma_vals[j]:
                exit_pos = j
                break
            j += 1
        if exit_pos is None:
            exit_pos = min(target, n - 1)
        exits.iloc[exit_pos] = True

    entries = entries & ~exits

    return entries, exits