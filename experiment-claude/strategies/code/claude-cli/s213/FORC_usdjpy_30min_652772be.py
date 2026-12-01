import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "fix_hour": (0, 23, "int"),
    "pre_bars": (2, 8, "int"),
    "pre_z": (0.5, 3.0, "float"),
    "sma_long": (20, 120, "int"),
    "hold_bars": (2, 10, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, fix_hour, pre_bars, pre_z, sma_long, hold_bars):
    close = df["close"]
    log_close = np.log(close)

    # Presión previa al fixing: variación log sobre pre_bars barras
    pre_move = log_close - log_close.shift(pre_bars)

    # Volatilidad: STD de retornos log de 30min sobre vol_n barras (fijo, no libre)
    vol_n = 40
    log_ret = log_close.diff()
    sigma = log_ret.rolling(vol_n, min_periods=vol_n).std()

    # Filtro de mediana de volatilidad (fijo, no libre) y piso relativo (fijo)
    vol_med_n = 96
    vol_floor = 0.5
    sigma_med = sigma.rolling(vol_med_n, min_periods=vol_med_n).median()

    # z-score de la presión pre-fixing
    pre_z_score = pre_move / sigma.replace(0, np.nan)

    # Estructura de medio plazo
    sma = close.rolling(sma_long, min_periods=sma_long).mean()

    # ATR(14) de 30min (fijo, no libre)
    atr = _true_range(df).rolling(14, min_periods=14).mean()

    is_fix_bar = pd.Series(df.index.hour == fix_hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["pre_move"] = pre_move
    out["sigma"] = sigma
    out["sigma_med"] = sigma_med
    out["pre_z_score"] = pre_z_score
    out["sma_long"] = sma
    out["atr14"] = atr
    out["is_fix_bar"] = is_fix_bar.astype(float)
    return out


def generate_signals(df, fix_hour, pre_bars, pre_z, sma_long, hold_bars):
    close = df["close"]
    ind = indicators(df, fix_hour, pre_bars, pre_z, sma_long, hold_bars)

    is_fix_bar = ind["is_fix_bar"] > 0.5
    vol_floor = 0.5

    cond_pressure = ind["pre_z_score"] < -pre_z
    cond_structure = close > ind["sma_long"]
    cond_vol = ind["sigma"] > (vol_floor * ind["sigma_med"])

    valid = (
        ind["pre_move"].notna()
        & ind["sigma"].notna()
        & ind["sigma_med"].notna()
        & ind["sma_long"].notna()
        & ind["atr14"].notna()
    )

    entries = is_fix_bar & cond_pressure & cond_structure & cond_vol & valid
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    take_frac = 0.6
    stop_atr = 1.5

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = close.to_numpy()
    pre_move_vals = ind["pre_move"].to_numpy()
    atr_vals = ind["atr14"].to_numpy()

    for i in entry_idx:
        entry_price = close_vals[i]
        target_gain = take_frac * abs(pre_move_vals[i])
        stop_level = entry_price - stop_atr * atr_vals[i]
        max_j = min(i + hold_bars, n - 1)
        exit_j = max_j
        for j in range(i + 1, max_j + 1):
            price_j = close_vals[j]
            if price_j <= stop_level:
                exit_j = j
                break
            gain_j = math.log(price_j) - math.log(entry_price)
            if gain_j >= target_gain:
                exit_j = j
                break
        exits.iloc[exit_j] = True

    return entries, exits