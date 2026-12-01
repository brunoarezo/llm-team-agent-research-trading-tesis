import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (80, 300, "int"),
    "corta_n": (5, 30, "int"),
    "rsi_n": (7, 21, "int"),
    "rsi_in": (30.0, 50.0, "float"),
    "stop_atr": (1.5, 4.0, "float"),
}


def _rsi(close, n):
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / n, min_periods=n, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / n, min_periods=n, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.fillna(50.0)
    return rsi


def _atr(df, n=14):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.ewm(alpha=1.0 / n, min_periods=n, adjust=False).mean()
    return atr


def indicators(df, ma_n, corta_n, rsi_n, rsi_in, stop_atr):
    close = df["close"]

    ma_larga = close.rolling(ma_n, min_periods=ma_n).mean()
    ma_corta = close.rolling(corta_n, min_periods=corta_n).mean()
    rsi = _rsi(close, rsi_n)
    atr14 = _atr(df, 14)

    regime = close > ma_larga
    pullback = (rsi <= rsi_in) | (close < ma_corta)

    out = pd.DataFrame(index=df.index)
    out["ma_larga"] = ma_larga
    out["ma_corta"] = ma_corta
    out["rsi"] = rsi
    out["atr14"] = atr14
    out["regime"] = regime.astype(float)
    out["pullback"] = pullback.astype(float)
    out["stop_atr_mult"] = stop_atr
    return out


def generate_signals(df, ma_n, corta_n, rsi_n, rsi_in, stop_atr):
    close = df["close"]
    n = len(df)

    ma_larga = close.rolling(ma_n, min_periods=ma_n).mean()
    ma_corta = close.rolling(corta_n, min_periods=corta_n).mean()
    rsi = _rsi(close, rsi_n)
    atr14 = _atr(df, 14)

    rsi_out = min(rsi_in + 25.0, 80.0)
    corta_margen = 1.003  # 0.3% de margen sobre la media corta para la salida

    regime = close > ma_larga
    pullback = (rsi <= rsi_in) | (close < ma_corta)

    raw_entry = (regime & pullback).fillna(False)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_in_trade = 0
    hold_max = ma_n  # límite de barras en la operación, ligado a la escala de la media larga

    close_arr = close.values
    ma_larga_arr = ma_larga.values
    ma_corta_arr = ma_corta.values
    rsi_arr = rsi.values
    atr_arr = atr14.values
    raw_entry_arr = raw_entry.values

    for i in range(n):
        if not in_position:
            if raw_entry_arr[i] and not np.isnan(ma_larga_arr[i]) and not np.isnan(atr_arr[i]):
                entries[i] = True
                in_position = True
                entry_price = close_arr[i]
                entry_atr = atr_arr[i]
                bars_in_trade = 0
            continue

        bars_in_trade += 1

        stop_hit = (not np.isnan(entry_atr)) and (
            close_arr[i] <= entry_price - stop_atr * entry_atr
        )
        regime_broken = (not np.isnan(ma_larga_arr[i])) and (close_arr[i] < ma_larga_arr[i])
        take_profit = (not np.isnan(ma_corta_arr[i])) and (
            close_arr[i] > ma_corta_arr[i] * corta_margen
        )
        rsi_exit = (not np.isnan(rsi_arr[i])) and (rsi_arr[i] >= rsi_out)
        time_exit = bars_in_trade >= hold_max

        if stop_hit or regime_broken or take_profit or rsi_exit or time_exit:
            exits[i] = True
            in_position = False
            entry_price = np.nan
            entry_atr = np.nan
            bars_in_trade = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits