import pandas as pd
import numpy as np

PARAM_SPACE = {
    "h_ini": (6, 18, "int"),
    "trend_ma": (10, 60, "int"),
    "pull_n": (5, 40, "int"),
    "pull_frac": (0.1, 2.0, "float"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, h_ini, trend_ma, pull_n, pull_frac, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    # Tendencia
    trend_sma = close.rolling(trend_ma, min_periods=trend_ma).mean()

    # ATR(14) sin usar la barra futura
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14, min_periods=14).mean()

    # Extremos de las pull_n barras PREVIAS a la actual (excluye la barra actual)
    roll_max_prev = high.shift(1).rolling(pull_n, min_periods=pull_n).max()
    roll_min_prev = low.shift(1).rolling(pull_n, min_periods=pull_n).min()

    # Mediana de volumen de las últimas 100 barras de la misma hora del día,
    # usando solo información estrictamente anterior (shift(1) antes de agrupar).
    hour = df.index.hour
    vol_prev = volume.shift(1)
    med_vol_by_hour = vol_prev.groupby(hour).transform(
        lambda s: s.rolling(100, min_periods=20).median()
    )

    out = pd.DataFrame(index=df.index)
    out["trend_sma"] = trend_sma
    out["atr14"] = atr14
    out["roll_max_prev"] = roll_max_prev
    out["roll_min_prev"] = roll_min_prev
    out["med_vol_by_hour"] = med_vol_by_hour
    out["volume"] = volume
    out["hour"] = hour
    return out


def generate_signals(df, h_ini, trend_ma, pull_n, pull_frac, hold_bars):
    ind = indicators(df, h_ini, trend_ma, pull_n, pull_frac, hold_bars)
    close = df["close"]

    win = 3  # ancho fijo de la ventana horaria barata de liquidez (horas)
    hour = ind["hour"]
    in_window = (hour >= h_ini) & (hour < (h_ini + win))

    trend_cond = close > ind["trend_sma"]

    pullback_cond = (ind["roll_max_prev"] - close) > (pull_frac * ind["atr14"])

    vol_cond = ind["volume"] < ind["med_vol_by_hour"]

    entries = in_window & trend_cond & pullback_cond & vol_cond
    entries = entries.fillna(False).astype(bool)

    # Salidas: liquidez volvió (breakout), invalidación (breakdown) o límite de tiempo
    breakout_exit = close > ind["roll_max_prev"]
    breakdown_exit = close < ind["roll_min_prev"]

    bar_pos = np.arange(len(df))
    entry_bar_idx = pd.Series(
        np.where(entries.values, bar_pos, np.nan), index=df.index
    ).ffill()
    bars_since_entry = bar_pos - entry_bar_idx.values
    time_exit = pd.Series(bars_since_entry >= hold_bars, index=df.index)
    time_exit = time_exit & entry_bar_idx.notna()

    exits = breakout_exit.fillna(False) | breakdown_exit.fillna(False) | time_exit
    exits = exits.fillna(False).astype(bool)

    return entries, exits