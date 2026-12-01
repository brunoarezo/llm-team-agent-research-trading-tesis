import pandas as pd
import numpy as np

PARAM_SPACE = {
    "imp_atr": (2.0, 6.0, "float"),
    "trend_len": (40, 250, "int"),
    "target_atr": (1.5, 4.5, "float"),
    "hold_max": (6, 30, "int"),
}

_K_SET = (4, 6, 9, 13)
_ATR_LEN = 20
_STOP_ATR = 1.6
_TREND_SLOPE_LAG = 10


def _atr(df, length):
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
    return tr.rolling(length, min_periods=length).mean()


def _trading_subseries_mask(df):
    # Barras cuya hora de broker es distinta de 00:00
    idx = df.index
    if hasattr(idx, "hour"):
        hours = idx.hour
    else:
        hours = pd.to_datetime(idx).hour
    return hours != 0


def indicators(df, imp_atr, trend_len, target_atr, hold_max):
    mask = _trading_subseries_mask(df)

    close_full = df["close"]
    atr_full = _atr(df, _ATR_LEN)

    # Subserie operable (solo barras != 00:00), preservando el índice original
    sub_close = close_full.where(mask)
    sub_atr = atr_full.where(mask)

    # Reindexado "denso" de la subserie para poder desplazar por posiciones
    # dentro de la subserie (no por tiempo calendario).
    sub_idx = df.index[mask]
    close_sub_dense = close_full.loc[sub_idx]
    atr_sub_dense = atr_full.loc[sub_idx]

    # ATR_prev(t,k): ATR calculado hasta la barra t-k (posiciones dentro de la subserie)
    # SMA de tendencia también calculada sobre la subserie
    sma_trend_sub = close_sub_dense.rolling(trend_len, min_periods=trend_len).mean()

    # Impulso máximo normalizado sobre el conjunto fijo de ventanas k
    impulse_max_norm = pd.Series(np.nan, index=sub_idx)
    for k in _K_SET:
        shifted_close = close_sub_dense.shift(k)
        shifted_atr = atr_sub_dense.shift(k)
        disp = close_sub_dense - shifted_close
        norm = disp / shifted_atr
        if impulse_max_norm.isna().all():
            impulse_max_norm = norm
        else:
            impulse_max_norm = pd.concat([impulse_max_norm, norm], axis=1).max(axis=1)

    trend_slope_up = sma_trend_sub > sma_trend_sub.shift(_TREND_SLOPE_LAG)
    above_trend = close_sub_dense > sma_trend_sub

    # Reexpandir al índice completo del df
    out = pd.DataFrame(index=df.index)
    out["atr"] = atr_full
    out["impulse_max_norm"] = impulse_max_norm.reindex(df.index)
    out["sma_trend"] = sma_trend_sub.reindex(df.index)
    out["trend_slope_up"] = trend_slope_up.reindex(df.index).astype(float)
    out["above_trend"] = above_trend.astype(float).reindex(df.index)
    out["is_tradeable_bar"] = mask.astype(float)

    return out


def generate_signals(df, imp_atr, trend_len, target_atr, hold_max):
    n = len(df)
    mask = _trading_subseries_mask(df)
    close_full = df["close"]
    atr_full = _atr(df, _ATR_LEN)

    sub_idx = df.index[mask]
    close_sub = close_full.loc[sub_idx].reset_index(drop=True)
    atr_sub = atr_full.loc[sub_idx].reset_index(drop=True)

    m = len(sub_idx)

    sma_trend_sub = close_sub.rolling(trend_len, min_periods=trend_len).mean()

    impulse_ok = pd.Series(False, index=range(m))
    for k in _K_SET:
        shifted_close = close_sub.shift(k)
        shifted_atr = atr_sub.shift(k)
        disp = close_sub - shifted_close
        cond = disp >= imp_atr * shifted_atr
        cond = cond.fillna(False)
        impulse_ok = impulse_ok | cond

    above_trend = close_sub > sma_trend_sub
    trend_slope_up = sma_trend_sub > sma_trend_sub.shift(_TREND_SLOPE_LAG)

    entry_cond_sub = (
        impulse_ok
        & above_trend.fillna(False)
        & trend_slope_up.fillna(False)
    )

    # Simular posiciones secuencialmente sobre la subserie (una sola posición abierta a la vez)
    entries_sub = np.zeros(m, dtype=bool)
    exits_sub = np.zeros(m, dtype=bool)

    close_vals = close_sub.values
    atr_vals = atr_sub.values
    entry_ok_vals = entry_cond_sub.values

    in_position = False
    entry_close = np.nan
    entry_atr = np.nan
    bars_held = 0

    for i in range(m):
        if in_position:
            bars_held += 1
            c = close_vals[i]
            hit_target = c >= entry_close + target_atr * entry_atr
            hit_stop = c <= entry_close - _STOP_ATR * entry_atr
            hit_time = bars_held >= hold_max
            if hit_target or hit_stop or hit_time:
                exits_sub[i] = True
                in_position = False
                entry_close = np.nan
                entry_atr = np.nan
                bars_held = 0
        else:
            if entry_ok_vals[i] and not np.isnan(atr_vals[i]):
                entries_sub[i] = True
                in_position = True
                entry_close = close_vals[i]
                entry_atr = atr_vals[i]
                bars_held = 0

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entries.loc[sub_idx] = entries_sub
    exits.loc[sub_idx] = exits_sub

    return entries, exits