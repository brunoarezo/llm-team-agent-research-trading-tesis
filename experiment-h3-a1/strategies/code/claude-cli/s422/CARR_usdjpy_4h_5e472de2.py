import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_deriva": (40, 250, "int"),
    "pct_vol": (0.3, 0.95, "float"),
    "n_ret": (10, 60, "int"),
    "k_ret": (0.4, 2.5, "float"),
    "hold_bars": (5, 40, "int"),
}


def indicators(df, n_deriva, pct_vol, n_ret, k_ret, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # --- deriva de financiación: SMA y su pendiente ---
    sma_deriva = close.rolling(n_deriva, min_periods=n_deriva).mean()
    slope_lag = max(int(n_deriva // 2), 1)
    sma_slope = sma_deriva - sma_deriva.shift(slope_lag)

    # --- régimen de calma: vol realizada 30 barras vs su percentil histórico ---
    returns = close.pct_change()
    vol30 = returns.rolling(30, min_periods=30).std()
    vol_threshold = vol30.rolling(500, min_periods=100).quantile(pct_vol)

    # --- ATR(20) clásico ---
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr20 = tr.rolling(20, min_periods=20).mean()

    # --- máximo de las últimas n_ret barras, excluyendo la barra actual ---
    rolling_max_n = close.rolling(n_ret, min_periods=n_ret).max().shift(1)

    # --- nivel de retroceso objetivo ---
    retrace_level = rolling_max_n - k_ret * atr20

    out = pd.DataFrame(
        {
            "sma_deriva": sma_deriva,
            "sma_slope": sma_slope,
            "vol30": vol30,
            "vol_threshold": vol_threshold,
            "atr20": atr20,
            "rolling_max_n": rolling_max_n,
            "retrace_level": retrace_level,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_deriva, pct_vol, n_ret, k_ret, hold_bars):
    close = df["close"]
    ind = indicators(df, n_deriva, pct_vol, n_ret, k_ret, hold_bars)

    deriva_activa = (close > ind["sma_deriva"]) & (ind["sma_slope"] > 0)
    calma = ind["vol30"] <= ind["vol_threshold"]
    retroceso = close <= ind["retrace_level"]

    raw_entry = deriva_activa & calma & retroceso
    raw_entry = raw_entry.fillna(False)

    valid = (
        ind["sma_deriva"].notna()
        & ind["sma_slope"].notna()
        & ind["vol30"].notna()
        & ind["vol_threshold"].notna()
        & ind["rolling_max_n"].notna()
        & ind["retrace_level"].notna()
    )
    raw_entry = raw_entry & valid

    close_vals = close.to_numpy()
    sma_deriva_vals = ind["sma_deriva"].to_numpy()
    recovery_vals = ind["rolling_max_n"].to_numpy()
    entry_candidate = raw_entry.to_numpy()

    n = len(close_vals)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0
    recovery_level = np.nan

    for i in range(n):
        if not in_position:
            if entry_candidate[i]:
                entries[i] = True
                in_position = True
                bars_in_trade = 0
                recovery_level = recovery_vals[i]
        else:
            bars_in_trade += 1
            cond_recupera = (
                not np.isnan(recovery_level) and close_vals[i] >= recovery_level
            )
            cond_hold = bars_in_trade >= hold_bars
            sma_i = sma_deriva_vals[i]
            cond_rompe = (not np.isnan(sma_i)) and (close_vals[i] < sma_i)

            if cond_recupera or cond_hold or cond_rompe:
                exits[i] = True
                in_position = False
                bars_in_trade = 0
                recovery_level = np.nan

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits