import pandas as pd
import numpy as np

PARAM_SPACE = {
    "base_lookback": (10, 90, "int"),
    "vol_window": (10, 60, "int"),
    "adapt_strength": (0.0, 1.2, "float"),
    "exit_buffer_atr": (0.0, 1.5, "float"),
}


def _effective_lookback(df, base_lookback, vol_window, adapt_strength):
    log_ret = np.log(df["close"] / df["close"].shift(1))
    rv = log_ret.rolling(vol_window, min_periods=vol_window).std()
    rv_med = rv.expanding(min_periods=vol_window).median()

    ratio = (rv_med / rv).replace([np.inf, -np.inf], np.nan)
    ratio = ratio.clip(lower=1e-6)

    scale = ratio.pow(adapt_strength)
    raw_L = base_lookback * scale

    lower = max(2, int(round(base_lookback / 3)))
    upper = max(lower + 1, int(round(base_lookback * 3)))
    raw_L = raw_L.clip(lower=lower, upper=upper)

    L = raw_L.round()
    L = L.fillna(base_lookback)
    L = L.clip(lower=lower, upper=upper).astype(int)
    return L, rv


def _atr(df, vol_window):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(vol_window, min_periods=vol_window).mean()
    return atr


def _sma_and_cum_ret(close, L):
    """Vectoriza SMA y retorno log acumulado para una ventana L variable por fila."""
    n = len(close)
    sma = pd.Series(np.nan, index=close.index)
    cum_ret = pd.Series(np.nan, index=close.index)
    log_close = np.log(close)
    close_vals = close.values
    log_vals = log_close.values
    L_vals = L.values

    for i in range(n):
        li = int(L_vals[i])
        if li < 1:
            continue
        start = i - li + 1
        if start < 0:
            continue
        window = close_vals[start : i + 1]
        sma.iloc[i] = window.mean()
        cum_ret.iloc[i] = log_vals[i] - log_vals[start]

    return sma, cum_ret


def indicators(df, base_lookback, vol_window, adapt_strength, exit_buffer_atr):
    close = df["close"]

    L, rv = _effective_lookback(df, base_lookback, vol_window, adapt_strength)
    atr = _atr(df, vol_window)
    sma, cum_ret = _sma_and_cum_ret(close, L)

    exit_threshold = sma * (1 - exit_buffer_atr * (atr / close))

    out = pd.DataFrame(index=df.index)
    out["effective_lookback"] = L.astype(float)
    out["realized_vol"] = rv
    out["atr"] = atr
    out["sma_L"] = sma
    out["cum_log_return_L"] = cum_ret
    out["exit_threshold"] = exit_threshold
    return out


def generate_signals(df, base_lookback, vol_window, adapt_strength, exit_buffer_atr):
    ind = indicators(df, base_lookback, vol_window, adapt_strength, exit_buffer_atr)
    close = df["close"]

    valid = ind["sma_L"].notna() & ind["cum_log_return_L"].notna()

    entries = valid & (close > ind["sma_L"]) & (ind["cum_log_return_L"] > 0)

    exit_cond_price = valid & (close < ind["exit_threshold"])
    exit_cond_ret = valid & (ind["cum_log_return_L"] < 0)
    exits = exit_cond_price | exit_cond_ret

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits