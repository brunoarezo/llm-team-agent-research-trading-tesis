import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_bajas": (2, 6, "int"),
    "vol_mult": (0.4, 1.2, "float"),
    "n_vol": (5, 30, "int"),
    "ret_umbral": (0.5, 3.0, "float"),
    "hold_bars": (4, 40, "int"),
}


def indicators(df, n_bajas, vol_mult, n_vol, ret_umbral, hold_bars):
    close = df["close"]
    volume = df["volume"]

    # (a) racha de caídas consecutivas: nº de barras hacia atrás con close < close anterior
    down_step = (close < close.shift(1)).astype(int)
    down_streak = down_step.groupby((down_step == 0).cumsum()).cumsum()

    # (b) agotamiento de actividad: volumen de la última barra vs media móvil previa
    vol_ma = volume.rolling(n_vol, min_periods=n_vol).mean().shift(1)
    vol_ratio = volume / vol_ma

    # (c) retorno acumulado de las últimas n_bajas barras, normalizado en std de 100 barras
    ret_1 = close.pct_change()
    cum_ret = close.pct_change(n_bajas)
    ret_std_100 = ret_1.rolling(100, min_periods=100).std()
    cum_ret_z = cum_ret / (ret_std_100 * np.sqrt(n_bajas))

    sma_exit = close.rolling(12, min_periods=12).mean()

    out = pd.DataFrame(index=df.index)
    out["down_streak"] = down_streak
    out["vol_ratio"] = vol_ratio
    out["cum_ret_z"] = cum_ret_z
    out["sma_exit"] = sma_exit
    return out


def generate_signals(df, n_bajas, vol_mult, n_vol, ret_umbral, hold_bars):
    close = df["close"]
    high = df["high"]

    ind = indicators(df, n_bajas, vol_mult, n_vol, ret_umbral, hold_bars)

    cond_streak = ind["down_streak"] >= n_bajas
    cond_vol = ind["vol_ratio"] < vol_mult
    cond_ret = ind["cum_ret_z"] < -ret_umbral

    entries = (cond_streak & cond_vol & cond_ret).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = close.to_numpy()
    high_vals = high.to_numpy()
    sma_vals = ind["sma_exit"].to_numpy()

    for i in entry_idx:
        entry_high = high_vals[i]
        limit = min(n - 1, i + hold_bars)
        exit_pos = limit  # por defecto, salida forzada por tiempo
        for j in range(i + 1, limit + 1):
            crossed_high = close_vals[j] > entry_high
            sma_j = sma_vals[j]
            crossed_sma = (not np.isnan(sma_j)) and (close_vals[j] > sma_j)
            if crossed_high or crossed_sma:
                exit_pos = j
                break
        exits.iloc[exit_pos] = True

    return entries, exits