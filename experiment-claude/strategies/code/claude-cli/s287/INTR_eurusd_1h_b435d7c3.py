import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vol_n": (10, 60, "int"),
    "k_move": (0.5, 3.0, "float"),
    "ma_n": (10, 80, "int"),
    "hold_bars": (2, 12, "int"),
    "tp_k": (0.5, 4.0, "float"),
}

_STOP_K = 2.5
_ATR_N = 14
_LONDON_FIX_HOUR_UTC = 15  # 16:00 hora de Londres ~ 15:00 UTC (horario estandar); se usa como referencia fija de la ventana horaria


def _log_return(df):
    return np.log(df["close"] / df["open"])


def _atr(df, n):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


def indicators(df, vol_n, k_move, ma_n, hold_bars, tp_k):
    bar_ret = _log_return(df)
    hourly_ret = np.log(df["close"] / df["close"].shift(1))
    vol = hourly_ret.rolling(vol_n, min_periods=vol_n).std()
    ma = df["close"].rolling(ma_n, min_periods=ma_n).mean()
    atr = _atr(df, _ATR_N)

    is_fix_hour = (df.index.hour == _LONDON_FIX_HOUR_UTC)

    threshold = -k_move * vol
    displacement = (bar_ret < threshold) & is_fix_hour
    trend_filter = df["close"] > ma

    out = pd.DataFrame(index=df.index)
    out["bar_return"] = bar_ret
    out["hourly_vol"] = vol
    out["move_threshold"] = threshold
    out["ma"] = ma
    out["atr"] = atr
    out["is_fix_hour"] = is_fix_hour.astype(float)
    out["displacement_signal"] = displacement.astype(float)
    out["trend_filter_ok"] = trend_filter.astype(float)
    return out


def generate_signals(df, vol_n, k_move, ma_n, hold_bars, tp_k):
    n = len(df)
    bar_ret = _log_return(df)
    hourly_ret = np.log(df["close"] / df["close"].shift(1))
    vol = hourly_ret.rolling(vol_n, min_periods=vol_n).std()
    ma = df["close"].rolling(ma_n, min_periods=ma_n).mean()
    atr = _atr(df, _ATR_N)

    is_fix_hour = (df.index.hour == _LONDON_FIX_HOUR_UTC)
    threshold = -k_move * vol
    displacement = (bar_ret < threshold) & is_fix_hour
    trend_filter = df["close"] > ma

    raw_entry = displacement & trend_filter & vol.notna() & ma.notna()

    # La entrada se ejecuta en la apertura de la barra SIGUIENTE a la senal
    # (la senal de la barra i habilita la entrada en la barra i+1).
    entries = pd.Series(False, index=df.index)
    entries.iloc[1:] = raw_entry.values[:-1]
    entries = entries.fillna(False)

    close = df["close"].values
    atr_vals = atr.values
    entries_arr = entries.values

    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_close = np.nan
    entry_atr = np.nan

    for i in range(n):
        if in_position:
            bars_since_entry = i - entry_idx
            hit_tp = (not np.isnan(entry_atr)) and (close[i] >= entry_close + tp_k * entry_atr)
            hit_sl = (not np.isnan(entry_atr)) and (close[i] <= entry_close - _STOP_K * entry_atr)
            time_exit = bars_since_entry >= hold_bars
            if hit_tp or hit_sl or time_exit:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                entry_close = np.nan
                entry_atr = np.nan
                # no permitir reentrada en la misma barra de salida
                continue

        if (not in_position) and entries_arr[i]:
            in_position = True
            entry_idx = i
            entry_close = close[i]
            entry_atr = atr_vals[i - 1] if i > 0 else np.nan

    entries_final = pd.Series(entries_arr, index=df.index)
    exits_final = pd.Series(exits_arr, index=df.index)

    # Evitar entrar y salir simultaneamente en la misma barra si ya habia posicion
    entries_final = entries_final & (~(entries_final & exits_final))

    return entries_final, exits_final