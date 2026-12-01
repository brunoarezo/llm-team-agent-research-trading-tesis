import numpy as np
import pandas as pd

PARAM_SPACE = {
    "trend_len": (60, 400, "int"),
    "mom_win": (5, 40, "int"),
    "mom_z": (0.25, 2.0, "float"),
    "atr_win": (8, 40, "int"),
    "trail_atr": (1.0, 5.0, "float"),
}

# Parametros fijos de la idea original que no se exploran como libres
# (se mantienen con el valor sugerido mas razonable para no exceder el
# limite de 5 parametros libres del contrato).
_SLOPE_WIN = 20
_VOL_WIN = 20
_VOL_CAP = 90.0
_MAX_HOLD = 60


def _atr(df, atr_win):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_win, min_periods=atr_win).mean()
    return atr


def indicators(df, trend_len, mom_win, mom_z, atr_win, trail_atr):
    close = df["close"]

    sma_trend = close.rolling(trend_len, min_periods=trend_len).mean()
    sma_slope_ref = sma_trend.shift(_SLOPE_WIN)

    atr = _atr(df, atr_win)

    mom_raw = close - close.shift(mom_win)
    mom_norm = mom_raw / (atr * np.sqrt(mom_win))

    realized_vol = close.pct_change().rolling(_VOL_WIN, min_periods=_VOL_WIN).std()
    vol_percentile = realized_vol.rolling(500, min_periods=_VOL_WIN).rank(pct=True) * 100.0

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["sma_slope_ref"] = sma_slope_ref
    out["atr"] = atr
    out["mom_raw"] = mom_raw
    out["mom_norm"] = mom_norm
    out["realized_vol"] = realized_vol
    out["vol_percentile"] = vol_percentile
    out["uptrend_structure"] = (close > sma_trend) & (sma_trend > sma_slope_ref)
    out["momentum_ok"] = mom_norm >= mom_z
    out["no_climax"] = vol_percentile < _VOL_CAP
    return out


def generate_signals(df, trend_len, mom_win, mom_z, atr_win, trail_atr):
    ind = indicators(df, trend_len, mom_win, mom_z, atr_win, trail_atr)
    close = df["close"]
    n = len(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    uptrend = ind["uptrend_structure"].to_numpy()
    momentum_ok = ind["momentum_ok"].to_numpy()
    no_climax = ind["no_climax"].to_numpy()
    sma_trend = ind["sma_trend"].to_numpy()
    atr_vals = ind["atr"].to_numpy()
    close_vals = close.to_numpy()

    valid = (
        ~np.isnan(sma_trend)
        & ~np.isnan(atr_vals)
        & ~pd.isna(ind["mom_norm"].to_numpy())
        & ~pd.isna(ind["vol_percentile"].to_numpy())
    )

    in_position = False
    bars_held = 0
    running_max_close = -np.inf

    for i in range(n):
        if not in_position:
            if valid[i] and uptrend[i] and momentum_ok[i] and no_climax[i]:
                entries.iloc[i] = True
                in_position = True
                bars_held = 0
                running_max_close = close_vals[i]
            continue

        # en posicion: actualizar estado y evaluar salidas sobre la barra actual
        bars_held += 1
        if close_vals[i] > running_max_close:
            running_max_close = close_vals[i]

        trailing_stop = running_max_close - trail_atr * atr_vals[i]
        structure_break = close_vals[i] < sma_trend[i]
        trail_hit = close_vals[i] < trailing_stop
        time_stop = bars_held >= _MAX_HOLD

        if trail_hit or structure_break or time_stop:
            exits.iloc[i] = True
            in_position = False
            bars_held = 0
            running_max_close = -np.inf

    return entries, exits