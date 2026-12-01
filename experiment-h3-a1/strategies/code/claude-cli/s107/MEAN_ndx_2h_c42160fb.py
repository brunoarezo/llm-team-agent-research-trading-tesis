import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_n": (50, 150, "int"),
    "band_n": (10, 30, "int"),
    "band_k": (1.0, 3.0, "float"),
    "rsi_n": (6, 22, "int"),
    "hold_max": (10, 40, "int"),
}


def indicators(df, trend_n, band_n, band_k, rsi_n, hold_max):
    close = df["close"]

    # Filtro de tendencia primaria (media larga sobre barras cerradas)
    sma_trend = close.rolling(window=trend_n, min_periods=trend_n).mean()

    # Banda inferior de reversión: media y desviación estándar cortas
    sma_band = close.rolling(window=band_n, min_periods=band_n).mean()
    std_band = close.rolling(window=band_n, min_periods=band_n).std(ddof=0)
    lower_band = sma_band - band_k * std_band

    # RSI clásico (medias de ganancias/pérdidas sobre barras cerradas)
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.rolling(window=rsi_n, min_periods=rsi_n).mean()
    avg_loss = loss.rolling(window=rsi_n, min_periods=rsi_n).mean()

    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.where(avg_loss != 0.0, 100.0)
    rsi = rsi.where(~(avg_gain == 0.0), 0.0)
    rsi = rsi.where(avg_gain.notna() & avg_loss.notna())

    out = pd.DataFrame(
        {
            "sma_trend": sma_trend,
            "sma_band": sma_band,
            "std_band": std_band,
            "lower_band": lower_band,
            "rsi": rsi,
        },
        index=df.index,
    )
    return out


def generate_signals(df, trend_n, band_n, band_k, rsi_n, hold_max):
    ind = indicators(df, trend_n, band_n, band_k, rsi_n, hold_max)
    close = df["close"]

    uptrend = close > ind["sma_trend"]
    below_band = close < ind["lower_band"]
    oversold = ind["rsi"] < 35.0
    cross_up = close > ind["sma_band"]

    valid = (
        ind["sma_trend"].notna()
        & ind["sma_band"].notna()
        & ind["lower_band"].notna()
        & ind["rsi"].notna()
    )

    raw_entry = (uptrend & below_band & oversold & valid).to_numpy()
    cross_up_vals = cross_up.fillna(False).to_numpy()
    hold_max_int = int(hold_max)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if not in_position:
            if raw_entry[i]:
                entries[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            if cross_up_vals[i] or bars_in_trade >= hold_max_int:
                exits[i] = True
                in_position = False

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits