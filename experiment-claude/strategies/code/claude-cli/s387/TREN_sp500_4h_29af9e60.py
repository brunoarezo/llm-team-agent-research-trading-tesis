import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_n": (10, 60, "int"),
    "exit_m": (3, 30, "int"),
    "vol_lookback": (5, 40, "int"),
    "vol_pct": (50.0, 90.0, "float"),
    "rank_window": (60, 500, "int"),
}


def indicators(df, entry_n, exit_m, vol_lookback, vol_pct, rank_window):
    close = df["close"]

    donchian_high = close.shift(1).rolling(window=entry_n, min_periods=entry_n).max()
    donchian_low = close.shift(1).rolling(window=exit_m, min_periods=exit_m).min()

    ret = close.pct_change()
    realized_vol = ret.rolling(window=vol_lookback, min_periods=vol_lookback).std()

    # Percentil histórico causal de la volatilidad realizada: para cada barra t,
    # se calcula el rango percentil de realized_vol[t] dentro de una ventana
    # móvil de 'rank_window' observaciones pasadas (incluyendo t), nunca usando
    # datos futuros ni la serie completa.
    def rolling_pct_rank(series, window):
        def _rank_last(arr):
            if np.isnan(arr[-1]):
                return np.nan
            valid = arr[~np.isnan(arr)]
            if len(valid) == 0:
                return np.nan
            return (valid <= arr[-1]).sum() / len(valid) * 100.0

        return series.rolling(window=window, min_periods=max(5, window // 4)).apply(
            _rank_last, raw=True
        )

    vol_rank_pct = rolling_pct_rank(realized_vol, rank_window)

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low"] = donchian_low
    out["realized_vol"] = realized_vol
    out["vol_rank_pct"] = vol_rank_pct
    return out


def generate_signals(df, entry_n, exit_m, vol_lookback, vol_pct, rank_window):
    ind = indicators(df, entry_n, exit_m, vol_lookback, vol_pct, rank_window)
    close = df["close"]

    breakout = close > ind["donchian_high"]
    calm_market = ind["vol_rank_pct"] < vol_pct

    entries = (breakout & calm_market).fillna(False)

    trailing_stop = close < ind["donchian_low"]
    vol_expansion = ind["vol_rank_pct"] > (100.0 - vol_pct)

    exits = (trailing_stop | vol_expansion).fillna(False)

    return entries, exits