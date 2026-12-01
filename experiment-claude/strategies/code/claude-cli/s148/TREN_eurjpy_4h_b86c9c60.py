import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (10, 60, "int"),
    "ma_trend": (20, 100, "int"),
    "slope_n": (5, 40, "int"),
    "atr_n": (7, 30, "int"),
    "trail_atr": (1.5, 5.0, "float"),
}


def indicators(df, donchian_n, ma_trend, slope_n, atr_n, trail_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Canal de Donchian: máximo de las donchian_n barras ANTERIORES (excluye la actual)
    donchian_upper = high.rolling(donchian_n).max().shift(1)

    # Media de tendencia y su pendiente (comparación causal contra hace slope_n barras)
    sma_trend = close.rolling(ma_trend).mean()
    sma_trend_slope = sma_trend - sma_trend.shift(slope_n)

    # ATR clásico (True Range causal, sin usar el close futuro)
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    out = pd.DataFrame(
        {
            "donchian_upper": donchian_upper,
            "sma_trend": sma_trend,
            "sma_trend_slope": sma_trend_slope,
            "atr": atr,
        },
        index=df.index,
    )
    return out


def generate_signals(df, donchian_n, ma_trend, slope_n, atr_n, trail_atr):
    ind = indicators(df, donchian_n, ma_trend, slope_n, atr_n, trail_atr)

    close = df["close"]
    donchian_upper = ind["donchian_upper"]
    sma_trend = ind["sma_trend"]
    slope = ind["sma_trend_slope"]
    atr = ind["atr"]

    breakout = close > donchian_upper
    trend_up = slope > 0

    raw_confirmed = (
        breakout
        & trend_up
        & donchian_upper.notna()
        & sma_trend.notna()
        & slope.notna()
        & atr.notna()
    )

    # La confirmación se calcula con la barra cerrada t; la entrada se ejecuta
    # en la barra siguiente (t+1), tal como pide la idea.
    entry_signal = raw_confirmed.shift(1).fillna(False).astype(bool)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.to_numpy()
    sma_vals = sma_trend.to_numpy()
    atr_vals = atr.to_numpy()
    entry_vals = entry_signal.to_numpy()

    in_position = False
    highest_close = np.nan

    for i in range(n):
        if in_position:
            c = close_vals[i]
            if np.isnan(highest_close) or c > highest_close:
                highest_close = c

            a = atr_vals[i]
            s = sma_vals[i]

            exit_trail = (not np.isnan(a)) and (
                c < highest_close - trail_atr * a
            )
            exit_trend = (not np.isnan(s)) and (c < s)

            if exit_trail or exit_trend:
                exits.iat[i] = True
                in_position = False
                highest_close = np.nan
            # no se permite reentrar en la misma barra en que se sale
            continue

        if entry_vals[i]:
            entries.iat[i] = True
            in_position = True
            highest_close = close_vals[i]

    return entries, exits