import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (8, 50, "int"),            # ventana para ATR, z-score de volumen y detección de rango
    "vol_k": (1.0, 4.0, "float"),   # umbral de z-score de volumen de tics para considerar "clímax"
    "ret_k": (0.3, 3.0, "float"),   # umbral de rendimiento (en ATR) para vela bajista amplia
    "max_bars": (4, 48, "int"),     # barras máximas en posición antes de salir por tiempo
    "stop_atr_mult": (0.05, 1.0, "float"),  # múltiplo de ATR bajo el mínimo de la barra de clímax para el stop
}


def indicators(df, n, vol_k, ret_k, max_bars, stop_atr_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=n, min_periods=n).mean()

    vol_mean = volume.rolling(window=n, min_periods=n).mean()
    vol_std = volume.rolling(window=n, min_periods=n).std(ddof=0)
    vol_zscore = (volume - vol_mean) / vol_std.replace(0, np.nan)

    bar_return = close - open_
    ret_atr = bar_return / atr.replace(0, np.nan)

    bar_range = (high - low).replace(0, np.nan)
    close_pos = (close - low) / bar_range  # 0 = cierre en el mínimo, 1 = cierre en el máximo

    # Detección del hueco de apertura semanal: primer bar de cada semana ISO.
    iso = df.index.isocalendar()
    week_id = iso["year"].astype(int) * 100 + iso["week"].astype(int)
    week_id = pd.Series(week_id.to_numpy(), index=df.index)
    new_week = week_id.ne(week_id.shift(1))
    if len(new_week) > 0:
        new_week.iloc[0] = False
    new_week = new_week.fillna(False).astype(bool)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["vol_zscore"] = vol_zscore
    out["ret_atr"] = ret_atr
    out["close_pos"] = close_pos
    out["new_week"] = new_week
    return out


def generate_signals(df, n, vol_k, ret_k, max_bars, stop_atr_mult):
    ind = indicators(df, n, vol_k, ret_k, max_bars, stop_atr_mult)
    vol_zscore = ind["vol_zscore"]
    ret_atr = ind["ret_atr"]
    atr = ind["atr"]
    close_pos = ind["close_pos"]
    new_week = ind["new_week"]

    climax = (
        (vol_zscore > vol_k)
        & (ret_atr < -ret_k)
        & (close_pos <= (1.0 / 3.0))
        & (~new_week)
        & atr.notna()
        & vol_zscore.notna()
        & ret_atr.notna()
        & close_pos.notna()
    )
    climax_arr = climax.fillna(False).to_numpy(dtype=bool)

    high = df["high"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    atr_arr = atr.to_numpy(dtype=float)

    n_bars = len(df)
    entries = pd.Series(False, index=df.index, dtype=bool)
    exits = pd.Series(False, index=df.index, dtype=bool)

    state = "flat"  # 'flat' -> 'pending_entry' (señal emitida, se ejecuta en la apertura siguiente) -> 'in_position'
    entry_bar = -1
    target_mid = np.nan
    stop_price = np.nan

    for i in range(n_bars):
        if state == "pending_entry":
            # La posición se abre en la apertura de esta barra (la siguiente a la señal).
            state = "in_position"
            entry_bar = i

        if state == "in_position":
            bars_held = i - entry_bar
            hit_target = high[i] >= target_mid
            hit_stop = low[i] <= stop_price
            timeout = bars_held >= max_bars
            if hit_target or hit_stop or timeout:
                exits.iat[i] = True
                state = "flat"

        if state == "flat":
            if climax_arr[i] and not np.isnan(atr_arr[i]):
                entries.iat[i] = True
                target_mid = (high[i] + low[i]) / 2.0
                stop_price = low[i] - stop_atr_mult * atr_arr[i]
                state = "pending_entry"

    entries = entries.astype(bool)
    exits = exits.astype(bool)
    return entries, exits