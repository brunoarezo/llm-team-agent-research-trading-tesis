import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_dow": (1, 3, "int"),
    "trend_window": (10, 60, "int"),
    "hold_bars": (6, 30, "int"),
    "vol_cap": (1.2, 3.5, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df, entry_dow, trend_window, hold_bars, vol_cap):
    close = df["close"]

    sma_trend = close.rolling(trend_window, min_periods=trend_window).mean()

    tr = _true_range(df)
    atr10 = tr.rolling(10, min_periods=10).mean()
    atr_median_250 = atr10.rolling(250, min_periods=250).median()

    dow = pd.Series(df.index.dayofweek, index=df.index)
    is_entry_dow = (dow == entry_dow).astype(int)

    above_trend = (close > sma_trend).astype(int)
    vol_ratio = atr10 / atr_median_250

    out = pd.DataFrame(
        {
            "sma_trend": sma_trend,
            "atr10": atr10,
            "atr_median_250": atr_median_250,
            "vol_ratio": vol_ratio,
            "is_entry_dow": is_entry_dow,
            "above_trend": above_trend,
        },
        index=df.index,
    )
    return out


def generate_signals(df, entry_dow, trend_window, hold_bars, vol_cap):
    close = df["close"]
    n = len(df)

    ind = indicators(df, entry_dow, trend_window, hold_bars, vol_cap)

    # Todas las condiciones evaluadas sobre la ultima barra CERRADA, desplazadas una posicion
    close_prev = close.shift(1)
    sma_prev = ind["sma_trend"].shift(1)
    vol_ratio_prev = ind["vol_ratio"].shift(1)

    dow = pd.Series(df.index.dayofweek, index=df.index)
    is_entry_dow_now = dow == entry_dow

    trend_ok = close_prev > sma_prev
    vol_ok = vol_ratio_prev <= vol_cap

    raw_entry = is_entry_dow_now & trend_ok & vol_ok
    raw_entry = raw_entry.fillna(False)

    # Salida por corte de tendencia (cierre de la barra cerrada previa por debajo de la sma)
    trend_break_prev = (close_prev < sma_prev).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            exit_now = False
            if trend_break_prev.iloc[i]:
                exit_now = True
            elif bars_in_trade >= hold_bars:
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0
            # mientras en posicion, no se evaluan nuevas entradas
            continue

        if raw_entry.iloc[i]:
            entries.iloc[i] = True
            in_position = True
            bars_in_trade = 0

    return entries, exits