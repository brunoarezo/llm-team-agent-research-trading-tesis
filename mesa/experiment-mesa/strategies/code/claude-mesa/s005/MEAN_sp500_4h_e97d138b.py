import pandas as pd
import numpy as np

PARAM_SPACE = {
    "drop_mult": (2.5, 6.0, "float"),
    "target_atr": (1.0, 3.5, "float"),
    "hold_max": (5, 35, "int"),
    "vol_mult": (1.0, 2.5, "float"),
}

_K_LIST = (5, 8, 11, 15)
_ATR_PERIOD = 20
_VOL_WINDOW = 50
_STOP_ATR = 2.0


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def _session_mask(df):
    # Barras cuya hora de broker es distinta de 00:00
    idx = df.index
    if hasattr(idx, "hour"):
        hours = idx.hour
    else:
        hours = pd.to_datetime(idx).hour
    return pd.Series(hours != 0, index=df.index)


def indicators(df, drop_mult, target_atr, hold_max, vol_mult):
    mask = _session_mask(df)

    tr = _true_range(df)
    atr_full = tr.rolling(window=_ATR_PERIOD, min_periods=_ATR_PERIOD).mean()

    sub_close = df["close"][mask]
    sub_volume = df["volume"][mask]
    sub_atr = atr_full[mask]

    # Volumen mediana 50 barras previas (de la subserie)
    vol_median_50 = sub_volume.rolling(window=_VOL_WINDOW, min_periods=_VOL_WINDOW).median().shift(1)

    # Para cada k, caida escalada por ATR_prev(t,k) (ATR hasta t-k inclusive)
    drop_cols = {}
    for k in _K_LIST:
        close_shift_k = sub_close.shift(k)
        atr_prev_k = sub_atr.shift(k)
        diff = sub_close - close_shift_k
        with np.errstate(divide="ignore", invalid="ignore"):
            scaled = diff / atr_prev_k.replace(0, np.nan)
        drop_cols[f"drop_scaled_k{k}"] = scaled

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr_full
    out["vol_median_50"] = np.nan
    out.loc[mask, "vol_median_50"] = vol_median_50.values
    out["vol_ratio"] = np.nan
    out.loc[mask, "vol_ratio"] = (sub_volume / vol_median_50.replace(0, np.nan)).values

    min_drop_scaled = pd.DataFrame(drop_cols).min(axis=1)
    out["min_drop_scaled"] = np.nan
    out.loc[mask, "min_drop_scaled"] = min_drop_scaled.values

    out["is_session_bar"] = mask.astype(int)

    return out


def generate_signals(df, drop_mult, target_atr, hold_max, vol_mult):
    n = len(df)
    mask = _session_mask(df)
    ind = indicators(df, drop_mult, target_atr, hold_max, vol_mult)

    close = df["close"]
    atr = ind["atr"]
    min_drop_scaled = ind["min_drop_scaled"]
    vol_ratio = ind["vol_ratio"]
    mask_vals = mask.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_arr = close.to_numpy(dtype=float)
    atr_arr = atr.to_numpy(dtype=float)
    drop_arr = min_drop_scaled.to_numpy(dtype=float)
    vol_arr = vol_ratio.to_numpy(dtype=float)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    hold_count = 0

    for t in range(n):
        if not mask_vals[t]:
            # barra de 00:00: no se evalua entrada/salida ni cuenta para hold_max
            continue

        if in_position:
            hold_count += 1
            c = close_arr[t]
            target_level = entry_price + target_atr * entry_atr
            stop_level = entry_price - _STOP_ATR * entry_atr
            if (not np.isnan(c)) and (c >= target_level):
                exits[t] = True
                in_position = False
            elif (not np.isnan(c)) and (c <= stop_level):
                exits[t] = True
                in_position = False
            elif hold_count >= hold_max:
                exits[t] = True
                in_position = False
            continue

        # buscar entrada solo si no hay posicion abierta
        cond_drop = (not np.isnan(drop_arr[t])) and (drop_arr[t] <= -drop_mult)
        cond_vol = (not np.isnan(vol_arr[t])) and (vol_arr[t] >= vol_mult)

        if cond_drop and cond_vol and (not np.isnan(atr_arr[t])) and (not np.isnan(close_arr[t])):
            entries[t] = True
            in_position = True
            entry_price = close_arr[t]
            entry_atr = atr_arr[t]
            hold_count = 0

    return pd.Series(entries, index=df.index), pd.Series(exits, index=df.index)