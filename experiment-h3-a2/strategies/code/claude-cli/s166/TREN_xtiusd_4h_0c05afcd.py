import pandas as pd
import numpy as np

PARAM_SPACE = {
    "fast_n": (5, 30, "int"),
    "slow_n": (30, 120, "int"),
    "vol_n": (5, 30, "int"),
    "vol_pct": (0.70, 0.95, "float"),
    "vol_exit_pct": (0.90, 0.99, "float"),
}


def indicators(df, fast_n, slow_n, vol_n, vol_pct, vol_exit_pct):
    close = df["close"]

    fast_ma = close.rolling(fast_n).mean()
    slow_ma = close.rolling(slow_n).mean()

    log_ret = np.log(close / close.shift(1))
    realized_vol = log_ret.rolling(vol_n).std()

    # Percentil móvil de la volatilidad realizada sobre las últimas 500 barras,
    # calculado solo con información pasada (rolling.apply usa ventana hacia atrás).
    lookback = 500

    def _rank_last(x):
        if np.isnan(x[-1]):
            return np.nan
        valid = x[~np.isnan(x)]
        if valid.size == 0:
            return np.nan
        return (valid <= x[-1]).sum() / valid.size

    vol_rank = realized_vol.rolling(lookback, min_periods=max(20, vol_n)).apply(
        _rank_last, raw=True
    )

    out = pd.DataFrame(index=df.index)
    out["fast_ma"] = fast_ma
    out["slow_ma"] = slow_ma
    out["realized_vol"] = realized_vol
    out["vol_rank"] = vol_rank
    out["trend_up"] = (close > slow_ma) & (fast_ma > slow_ma)
    out["regime_ok"] = vol_rank < vol_pct
    out["regime_panic"] = vol_rank > vol_exit_pct
    return out


def generate_signals(df, fast_n, slow_n, vol_n, vol_pct, vol_exit_pct):
    ind = indicators(df, fast_n, slow_n, vol_n, vol_pct, vol_exit_pct)
    close = df["close"]

    trend_up = ind["trend_up"].fillna(False)
    regime_ok = ind["regime_ok"].fillna(False)
    regime_panic = ind["regime_panic"].fillna(False)
    below_slow = (close < ind["slow_ma"]).fillna(False)

    entries = trend_up & regime_ok
    exits = below_slow | regime_panic

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits