import pandas as pd
import numpy as np

PARAM_SPACE = {
    "cap_mult": (1.0, 4.0, "float"),
    "vol_ratio": (1.2, 4.0, "float"),
    "close_frac": (0.1, 0.5, "float"),
    "ma_len": (50, 250, "int"),
    "stop_atr": (0.5, 3.0, "float"),
}

_HOLD_MAX = 24  # barras máximas en la posición (1h -> 1 día aprox)
_VOL_LEN = 48
_ATR_LEN = 14
_MEDIAN_VOL_LEN = 120


def indicators(df, cap_mult, vol_ratio, close_frac, ma_len, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    log_ret = np.log(close / close.shift(1))
    ret_std = log_ret.rolling(_VOL_LEN, min_periods=_VOL_LEN).std()

    median_vol = volume.rolling(_MEDIAN_VOL_LEN, min_periods=_MEDIAN_VOL_LEN).median()
    vol_ratio_val = volume / median_vol

    rng = (high - low).replace(0, np.nan)
    close_pos = (close - low) / rng

    ma = close.rolling(ma_len, min_periods=ma_len).mean()

    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(_ATR_LEN, min_periods=_ATR_LEN).mean()

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["ret_std"] = ret_std
    out["vol_ratio_val"] = vol_ratio_val
    out["close_pos"] = close_pos
    out["ma"] = ma
    out["atr"] = atr
    out["cap_threshold"] = -cap_mult * ret_std
    return out


def generate_signals(df, cap_mult, vol_ratio, close_frac, ma_len, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ind = indicators(df, cap_mult, vol_ratio, close_frac, ma_len, stop_atr)

    # Condiciones evaluadas sobre la barra PREVIA (ya cerrada), señal aplicada
    # en la apertura de la barra siguiente -> todo se evalúa con shift(1).
    cap_log_ret = ind["log_ret"].shift(1)
    cap_threshold = ind["cap_threshold"].shift(1)
    cap_vol_ratio = ind["vol_ratio_val"].shift(1)
    cap_close_pos = ind["close_pos"].shift(1)
    cap_close = close.shift(1)
    cap_ma = ind["ma"].shift(1)

    cap_high = high.shift(1)
    cap_low = low.shift(1)

    cond_capitulation = cap_log_ret < cap_threshold
    cond_volume = cap_vol_ratio > vol_ratio
    cond_close_low = cap_close_pos < close_frac
    cond_trend = cap_close > cap_ma

    entries_raw = cond_capitulation & cond_volume & cond_close_low & cond_trend
    entries = entries_raw.fillna(False)

    # Nivel de referencia de la barra de capitulación: se fija en el momento
    # de la entrada y se mantiene constante mientras dura la posición.
    cap_high_at_entry = cap_high.where(entries)
    cap_low_at_entry = cap_low.where(entries)
    atr_at_entry = ind["atr"].shift(1).where(entries)

    active_cap_high = cap_high_at_entry.ffill()
    active_cap_low = cap_low_at_entry.ffill()
    active_atr = atr_at_entry.ffill()

    # Contador de barras transcurridas desde la última entrada.
    entry_idx = pd.Series(np.where(entries, np.arange(len(df)), np.nan), index=df.index).ffill()
    bars_since_entry = pd.Series(np.arange(len(df)), index=df.index) - entry_idx

    exit_profit = close >= active_cap_high
    exit_stop = close < (active_cap_low - stop_atr * active_atr)
    exit_time = bars_since_entry >= _HOLD_MAX

    exits_raw = exit_profit | exit_stop | exit_time
    exits = exits_raw.fillna(False) & entry_idx.notna()

    return entries, exits