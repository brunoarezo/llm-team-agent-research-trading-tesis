import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "squeeze_lookback": (30, 120, "int"),
    "squeeze_rank": (0.05, 0.4, "float"),
    "breakout_lookback": (8, 40, "int"),
    "atr_stop": (1.0, 4.0, "float"),
    "max_hold": (8, 48, "int"),
}


def indicators(df, squeeze_lookback, squeeze_rank, breakout_lookback, atr_stop, max_hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    returns = close.pct_change()

    # Volatilidad realizada (desviación típica de retornos) de squeeze_lookback barras
    realized_vol = returns.rolling(squeeze_lookback).std()

    # Percentil de la volatilidad actual dentro de sus últimas 300 lecturas
    def _pct_rank(x):
        if np.isnan(x[-1]):
            return np.nan
        valid = x[~np.isnan(x)]
        if len(valid) == 0:
            return np.nan
        return (valid < x[-1]).sum() / len(valid)

    vol_pct_rank = realized_vol.rolling(300, min_periods=squeeze_lookback).apply(
        _pct_rank, raw=True
    )

    # Máximo de las últimas breakout_lookback barras, excluyendo la actual
    rolling_max_excl = high.shift(1).rolling(breakout_lookback).max()

    # ATR(14)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14).mean()

    # Mediana histórica de la volatilidad realizada (solo pasado, expanding)
    vol_median_hist = realized_vol.expanding(min_periods=squeeze_lookback).median()

    out = pd.DataFrame(index=df.index)
    out["realized_vol"] = realized_vol
    out["vol_pct_rank"] = vol_pct_rank
    out["rolling_max_excl"] = rolling_max_excl
    out["atr14"] = atr14
    out["vol_median_hist"] = vol_median_hist
    return out


def generate_signals(df, squeeze_lookback, squeeze_rank, breakout_lookback, atr_stop, max_hold):
    close = df["close"]
    ind = indicators(
        df,
        squeeze_lookback=squeeze_lookback,
        squeeze_rank=squeeze_rank,
        breakout_lookback=breakout_lookback,
        atr_stop=atr_stop,
        max_hold=max_hold,
    )

    squeeze_condition = ind["vol_pct_rank"] <= squeeze_rank
    breakout_condition = close > ind["rolling_max_excl"]

    raw_entry = squeeze_condition & breakout_condition
    # Entrada en la barra siguiente a la señal
    entry_signal = raw_entry.shift(1).fillna(False).astype(bool)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    atr_vals = ind["atr14"].values
    realized_vol_vals = ind["realized_vol"].values
    vol_median_vals = ind["vol_median_hist"].values
    entry_signal_vals = entry_signal.values

    in_position = False
    bars_in_trade = 0
    max_close_since_entry = -np.inf

    for i in range(n):
        if not in_position:
            if entry_signal_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0
                max_close_since_entry = close_vals[i]
                continue
        else:
            bars_in_trade += 1
            if close_vals[i] > max_close_since_entry:
                max_close_since_entry = close_vals[i]

            exit_now = False

            atr_i = atr_vals[i]
            if not np.isnan(atr_i) and atr_i > 0:
                stop_level = max_close_since_entry - atr_stop * atr_i
                if close_vals[i] < stop_level:
                    exit_now = True

            rv = realized_vol_vals[i]
            vm = vol_median_vals[i]
            if not exit_now and not np.isnan(rv) and not np.isnan(vm) and vm > 0:
                if rv > 2.0 * vm:
                    exit_now = True

            if not exit_now and bars_in_trade >= max_hold:
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0
                max_close_since_entry = -np.inf

    return entries, exits