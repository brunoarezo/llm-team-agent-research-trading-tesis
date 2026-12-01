import pandas as pd
import numpy as np

PARAM_SPACE = {
    "fix_hour": (12, 17, "int"),
    "k": (0.2, 2.5, "float"),
    "atr_period": (10, 30, "int"),
    "n_bars_exit": (2, 8, "int"),
    "stop_atr_mult": (0.5, 2.5, "float"),
}


def indicators(df, fix_hour, k, atr_period, n_bars_exit, stop_atr_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]
    idx = df.index

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()

    # Barra de fijación: la que arranca en fix_hour:30 (bar de 30min).
    fix_mask = pd.Series(
        (idx.hour == fix_hour) & (idx.minute == 30), index=idx
    )

    # Desplazamiento anómalo de la barra de fijación respecto a la barra previa,
    # normalizado por ATR. Solo usa datos hasta la barra actual.
    displacement = (close - prev_close) / atr.replace(0, np.nan)

    # Media de volumen de las últimas 20 barras de fijación (sesiones previas,
    # sin incluir la actual: shift(1) evita usar información del propio día).
    vol_at_fix = volume.where(fix_mask)
    vol_fix_only = vol_at_fix.dropna()
    vol_avg_fix_only = vol_fix_only.rolling(20, min_periods=5).mean().shift(1)
    vol_avg_fix = vol_avg_fix_only.reindex(idx)
    vol_ratio = volume / vol_avg_fix.replace(0, np.nan)

    out = pd.DataFrame(index=idx)
    out["atr"] = atr
    out["displacement"] = displacement
    out["vol_ratio"] = vol_ratio
    out["fix_mask"] = fix_mask.astype(int)
    return out


def generate_signals(df, fix_hour, k, atr_period, n_bars_exit, stop_atr_mult):
    ind = indicators(df, fix_hour, k, atr_period, n_bars_exit, stop_atr_mult)
    atr = ind["atr"]
    displacement = ind["displacement"]
    vol_ratio = ind["vol_ratio"]
    fix_mask = ind["fix_mask"].astype(bool)

    vol_mult = 1.3  # confirma flujo forzado, no deriva

    # Barra de fijación empujada anómalamente a la baja + volumen elevado.
    anomaly = fix_mask & (displacement < -k) & (vol_ratio > vol_mult)
    anomaly = anomaly.fillna(False)

    # Se entra en la apertura de la barra SIGUIENTE a la de fijación.
    entries = anomaly.shift(1).fillna(False).astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    close = df["close"].to_numpy()
    high = df["high"].to_numpy()
    low = df["low"].to_numpy()
    open_ = df["open"].to_numpy()
    atr_vals = atr.to_numpy()

    entry_positions = np.flatnonzero(entries.to_numpy())

    for i in entry_positions:
        if np.isnan(atr_vals[i]):
            continue

        entry_price = open_[i]
        # close_pre = cierre de la barra anterior a la de fijación.
        # La barra de fijación es i-1, así que close_pre = close[i-2].
        target_level = close[i - 2] if i - 2 >= 0 else np.nan
        stop_level = entry_price - stop_atr_mult * atr_vals[i]

        end = min(i + n_bars_exit, n)
        exit_idx = None
        for j in range(i, end):
            hit_target = (not np.isnan(target_level)) and high[j] >= target_level
            hit_stop = low[j] <= stop_level
            if hit_target or hit_stop:
                exit_idx = j
                break

        if exit_idx is None:
            exit_idx = min(i + n_bars_exit - 1, n - 1)

        exits.iloc[exit_idx] = True

    return entries, exits