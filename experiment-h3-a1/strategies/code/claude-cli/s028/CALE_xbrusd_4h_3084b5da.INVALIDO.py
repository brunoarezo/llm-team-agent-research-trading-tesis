import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vol_lookback": (10, 40, "int"),
    "vol_percentile": (60.0, 95.0, "float"),
    "atr_period": (5, 30, "int"),
    "atr_mult": (1.0, 4.0, "float"),
}

# Ventana fija (no es un parámetro libre) que aproxima "un año" de barras de 4h
# para el crudo Brent, usada solo como referencia de la distribución de volatilidad.
_ANNUAL_WINDOW = 1500


def indicators(df, vol_lookback, vol_percentile, atr_period, atr_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    # --- ATR causal (para el stop de protección) ---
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

    # --- Volatilidad realizada (rolling) y su rango percentil dentro de la
    # distribución de los últimos ~12 meses, calculado solo con datos pasados ---
    log_ret = np.log(close / close.shift(1))
    realized_vol = log_ret.rolling(vol_lookback, min_periods=vol_lookback).std()

    min_p = max(vol_lookback * 3, 30)
    vol_rank = realized_vol.rolling(_ANNUAL_WINDOW, min_periods=min_p).rank(pct=True) * 100.0

    # --- Estructura semanal: apertura del viernes y posición dentro de la semana ---
    weekday = df.index.weekday
    week = df.index.to_period("W")
    is_friday = pd.Series(weekday == 4, index=df.index)

    friday_open_raw = open_.where(is_friday)
    # ffill hacia adelante dentro de cada semana: solo usa barras pasadas de esa semana
    friday_open = friday_open_raw.groupby(week).ffill()

    grp_close = close.groupby(week)
    grp_size = grp_close.transform("size")
    idx_in_group = grp_close.cumcount()
    pos_from_end = grp_size - idx_in_group - 1  # 0 = última barra de la semana, 1 = penúltima

    friday_close_block = is_friday & (pos_from_end <= 1)
    price_drop = close - friday_open
    low_vol_regime = vol_rank <= vol_percentile

    entry_signal = (
        friday_close_block
        & (price_drop < 0)
        & low_vol_regime
        & friday_open.notna()
        & vol_rank.notna()
        & atr.notna()
    )

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["realized_vol"] = realized_vol
    out["vol_rank"] = vol_rank
    out["friday_open"] = friday_open
    out["price_drop"] = price_drop
    out["pos_from_end"] = pos_from_end.astype(float)
    out["friday_close_block"] = friday_close_block.astype(float)
    out["entry_signal"] = entry_signal.astype(float)
    return out


def generate_signals(df, vol_lookback, vol_percentile, atr_period, atr_mult):
    ind = indicators(df, vol_lookback, vol_percentile, atr_period, atr_mult)
    entry_raw = ind["entry_signal"].fillna(0.0).astype(bool).to_numpy()
    atr_vals = ind["atr"].to_numpy()
    close_vals = df["close"].to_numpy()
    low_vals = df["low"].to_numpy()

    week = df.index.to_period("W")
    n = len(df)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    stop_level = -np.inf
    entry_week = None

    for i in range(n):
        if in_position:
            # Stop de protección: 2.5 ATR (parametrizable) por debajo de la entrada
            if low_vals[i] <= stop_level:
                exits[i] = True
                in_position = False
                continue
            # Cierre en la primera barra de la semana siguiente (reapertura del lunes)
            if week[i] != entry_week:
                exits[i] = True
                in_position = False
                continue

        if (not in_position) and entry_raw[i] and not math.isnan(atr_vals[i]):
            entries[i] = True
            in_position = True
            stop_level = close_vals[i] - atr_mult * atr_vals[i]
            entry_week = week[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits