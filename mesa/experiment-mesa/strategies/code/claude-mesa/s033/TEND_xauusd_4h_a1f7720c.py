import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (8, 20, "int"),
    "rho_max": (-0.24, 0.08, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def _rolling_rho1(close, n):
    r = close.diff()
    r1 = r.shift(1)
    rr = r * r1
    r2 = r * r

    num = rr.rolling(window=n, min_periods=n).sum() - rr.iloc[:1].fillna(0).reindex(rr.index, fill_value=0) * 0
    # need sum from t=2..n of r_t*r_{t-1}, i.e. over window of n closes there are n-1 products
    # build explicitly using rolling apply-free approach: shift alignment handles this since
    # rr at position t corresponds to r_t*r_{t-1}; summing n values in window on rr column
    # would include one extra lag term. We correct by excluding the first product in the window.

    return num


def indicators(df, n, rho_max):
    close = df["close"]

    atr20 = _true_range(df).rolling(window=20, min_periods=20).mean()

    close_n_ago = close.shift(n)
    magnitude = close - close_n_ago

    r = close.diff()

    # rho1 over the window of n closes (n-1 valid returns, n-2 products)
    r_shift1 = r.shift(1)
    prod = r * r_shift1
    sq = r * r

    # sum of products for t=2..n within window: that's sum over last (n-1) values of `prod`
    # (prod at index t uses r_t and r_{t-1}; for the window ending at current bar with n closes,
    # valid r's are r_{t-n+2}..r_t, i.e. n-1 returns, and valid products are n-2 terms:
    # t = current-n+3 .. current)
    num = prod.rolling(window=n - 1, min_periods=n - 1).sum()
    den = sq.rolling(window=n - 1, min_periods=n - 1).sum()

    rho1 = num / den
    rho1 = rho1.where(den > 0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["atr20"] = atr20
    out["magnitude"] = magnitude
    out["rho1"] = rho1
    out["threshold"] = 1.6 * atr20
    return out


def generate_signals(df, n, rho_max):
    close = df["close"]
    ind = indicators(df, n, rho_max)

    atr20 = ind["atr20"]
    magnitude = ind["magnitude"]
    rho1 = ind["rho1"]

    cond_mag = magnitude >= 1.6 * atr20
    cond_rho = rho1 <= rho_max
    has_signal = rho1.notna() & atr20.notna() & magnitude.notna()

    raw_entry = cond_mag & cond_rho & has_signal
    entry_signal = raw_entry.shift(1).fillna(False).astype(bool)

    n_bars = len(df)
    in_position = np.zeros(n_bars, dtype=bool)
    entry_idx = np.full(n_bars, -1, dtype=np.int64)
    entry_price_atr = np.full(n_bars, np.nan)
    entry_price_close = np.full(n_bars, np.nan)

    entries = np.zeros(n_bars, dtype=bool)
    exits = np.zeros(n_bars, dtype=bool)

    close_vals = close.values
    open_vals = df["open"].values
    atr20_vals = atr20.values
    entry_signal_vals = entry_signal.values

    position_open = False
    bars_held = 0
    p_entry = np.nan
    atr_entry = np.nan

    for i in range(n_bars):
        if position_open:
            bars_held += 1
            c = close_vals[i]
            stop_hit = c <= p_entry - 3.0 * atr_entry
            target_hit = c >= p_entry + 2.0 * atr_entry
            time_hit = bars_held >= 17
            if stop_hit or target_hit or time_hit:
                exits[i] = True
                position_open = False
                bars_held = 0
                p_entry = np.nan
                atr_entry = np.nan
        else:
            if entry_signal_vals[i]:
                entries[i] = True
                position_open = True
                bars_held = 0
                p_entry = open_vals[i]
                atr_entry_candidate = atr20_vals[i - 1] if i - 1 >= 0 else np.nan
                atr_entry = atr_entry_candidate

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s