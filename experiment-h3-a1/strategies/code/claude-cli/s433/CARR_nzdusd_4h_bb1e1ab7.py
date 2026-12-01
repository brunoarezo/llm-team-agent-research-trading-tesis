import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_lookback": (8, 60, "int"),
    "vol_pct": (20, 65, "int"),
    "stop_vol_pct": (65, 95, "int"),
    "hold_bars": (8, 100, "int"),
}


def _realized_vol(df, vol_lookback):
    returns = np.log(df["close"] / df["close"].shift(1))
    return returns.rolling(vol_lookback).std()


def _rolling_rank_pct(series, window=250):
    # Percentil (0-100) del valor actual dentro de su propia ventana histórica,
    # usando solo datos hasta la barra actual (sin mirar el futuro).
    def _pct_rank(x):
        if np.isnan(x.iloc[-1]):
            return np.nan
        valid = x.dropna()
        if len(valid) < 2:
            return np.nan
        current = valid.iloc[-1]
        return 100.0 * (valid <= current).sum() / len(valid)

    return series.rolling(window, min_periods=2).apply(_pct_rank, raw=False)


def indicators(df, vol_lookback, vol_pct, stop_vol_pct, hold_bars):
    realized_vol = _realized_vol(df, vol_lookback)
    vol_rank = _rolling_rank_pct(realized_vol, window=250)

    out = pd.DataFrame(index=df.index)
    out["realized_vol"] = realized_vol
    out["vol_rank_pct"] = vol_rank
    out["entry_threshold"] = float(vol_pct)
    out["exit_threshold"] = float(stop_vol_pct)
    return out


def generate_signals(df, vol_lookback, vol_pct, stop_vol_pct, hold_bars):
    ind = indicators(df, vol_lookback, vol_pct, stop_vol_pct, hold_bars)
    vol_rank = ind["vol_rank_pct"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    position_open = False
    bars_in_trade = 0

    vol_rank_vals = vol_rank.to_numpy()

    for i in range(n):
        vr = vol_rank_vals[i]

        if position_open:
            bars_in_trade += 1
            vol_disarm = (not np.isnan(vr)) and (vr > stop_vol_pct)
            time_stop = bars_in_trade >= hold_bars
            if vol_disarm or time_stop:
                exits.iat[i] = True
                position_open = False
                bars_in_trade = 0
        else:
            calm_regime = (not np.isnan(vr)) and (vr < vol_pct)
            if calm_regime:
                entries.iat[i] = True
                position_open = True
                bars_in_trade = 0

    return entries, exits