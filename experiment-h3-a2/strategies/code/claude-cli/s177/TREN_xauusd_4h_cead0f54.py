import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (10, 60, "int"),
    "trend_n": (10, 60, "int"),
    "slope_n": (3, 20, "int"),
    "vol_n": (5, 30, "int"),
    "vol_ratio": (0.3, 1.0, "float"),
}


def indicators(df, donchian_n, trend_n, slope_n, vol_n, vol_ratio):
    close = df["close"]
    high = df["high"]

    # Máximo de las N barras anteriores, excluyendo la barra actual (sin lookahead).
    donchian_high = high.rolling(donchian_n).max().shift(1)

    # Media móvil de tendencia y su pendiente medida sobre slope_n barras atrás.
    ma_trend = close.rolling(trend_n).mean()
    ma_slope = ma_trend - ma_trend.shift(slope_n)

    # Volatilidad realizada: desviación típica de retornos sobre vol_n barras.
    returns = close.pct_change()
    vol = returns.rolling(vol_n).std()

    out = pd.DataFrame(
        {
            "donchian_high": donchian_high,
            "ma_trend": ma_trend,
            "ma_slope": ma_slope,
            "returns": returns,
            "vol": vol,
        },
        index=df.index,
    )
    return out


def generate_signals(df, donchian_n, trend_n, slope_n, vol_n, vol_ratio):
    ind = indicators(df, donchian_n, trend_n, slope_n, vol_n, vol_ratio)

    close_vals = df["close"].values
    donchian_high_vals = ind["donchian_high"].values
    ma_trend_vals = ind["ma_trend"].values
    ma_slope_vals = ind["ma_slope"].values
    vol_vals = ind["vol"].values

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    raw_entry = (
        (close_vals > donchian_high_vals)
        & (ma_slope_vals > 0)
        & ~np.isnan(donchian_high_vals)
        & ~np.isnan(ma_slope_vals)
    )

    in_position = False
    vol_at_entry = np.nan

    for i in range(n):
        if not in_position:
            if raw_entry[i] and not np.isnan(vol_vals[i]):
                entries[i] = True
                in_position = True
                vol_at_entry = vol_vals[i]
        else:
            vol_contraction = (
                not np.isnan(vol_vals[i])
                and not np.isnan(vol_at_entry)
                and vol_vals[i] < vol_ratio * vol_at_entry
            )
            structural_stop = (
                not np.isnan(ma_trend_vals[i]) and close_vals[i] < ma_trend_vals[i]
            )
            if vol_contraction or structural_stop:
                exits[i] = True
                in_position = False
                vol_at_entry = np.nan

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s