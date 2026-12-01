import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_trend_period": (100, 400, "int"),
    "slope_lookback": (20, 120, "int"),
    "sma_pullback_period": (8, 50, "int"),
    "atr_period": (20, 80, "int"),
    "atr_mult": (1.0, 4.0, "float"),
}


def indicators(df, sma_trend_period, slope_lookback, sma_pullback_period, atr_period, atr_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    # Media de tendencia (base ~240 barras) y su pendiente medida sobre
    # 'slope_lookback' barras atras (sin usar informacion futura).
    sma_trend = close.rolling(sma_trend_period).mean()
    sma_trend_lag = sma_trend.shift(slope_lookback)
    sma_trend_slope = sma_trend - sma_trend_lag

    # Media corta usada para detectar el retroceso/reentrada (base ~24 barras).
    sma_pullback = close.rolling(sma_pullback_period).mean()

    # ATR clasico (Wilder simplificado con media movil simple), base 48 barras.
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_period).mean()

    trend_up = (sma_trend_slope > 0) & (close > sma_trend)

    below_pullback = close < sma_pullback
    cross_back_up = below_pullback.shift(1).fillna(False) & (close > sma_pullback)

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["sma_trend_slope"] = sma_trend_slope
    out["sma_pullback"] = sma_pullback
    out["atr"] = atr
    out["atr_stop_distance"] = atr * atr_mult
    out["trend_up"] = trend_up.astype(float)
    out["cross_back_up"] = cross_back_up.astype(float)
    return out


def generate_signals(df, sma_trend_period, slope_lookback, sma_pullback_period, atr_period, atr_mult):
    ind = indicators(df, sma_trend_period, slope_lookback, sma_pullback_period, atr_period, atr_mult)

    close_vals = df["close"].values
    high_vals = df["high"].values
    sma_trend_vals = ind["sma_trend"].values
    atr_vals = ind["atr"].values
    trend_up_vals = ind["trend_up"].values > 0.5
    cross_back_up_vals = ind["cross_back_up"].values > 0.5

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    max_bars_in_trade = 120  # regla fija de la estrategia (no es un parametro libre)

    in_position = False
    entry_idx = -1
    running_max = np.nan

    for i in range(n):
        if in_position:
            # Maximo favorable alcanzado desde la entrada (solo usa la barra actual y anteriores).
            if np.isnan(running_max) or high_vals[i] > running_max:
                running_max = high_vals[i]

            bars_held = i - entry_idx

            exit_trend = (
                not np.isnan(sma_trend_vals[i]) and close_vals[i] < sma_trend_vals[i]
            )
            exit_atr = (
                not np.isnan(atr_vals[i])
                and not np.isnan(running_max)
                and (running_max - close_vals[i]) >= atr_mult * atr_vals[i]
            )
            exit_time = bars_held >= max_bars_in_trade

            if exit_trend or exit_atr or exit_time:
                exits[i] = True
                in_position = False
                entry_idx = -1
                running_max = np.nan
        else:
            valid_data = not np.isnan(sma_trend_vals[i]) and not np.isnan(atr_vals[i])
            if valid_data and trend_up_vals[i] and cross_back_up_vals[i]:
                entries[i] = True
                in_position = True
                entry_idx = i
                running_max = high_vals[i]

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s