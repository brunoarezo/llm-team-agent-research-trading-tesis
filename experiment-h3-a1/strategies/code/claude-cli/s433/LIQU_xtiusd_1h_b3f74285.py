import pandas as pd
import numpy as np

PARAM_SPACE = {
    "settle_hour": (14, 22, "int"),
    "push_atr": (0.5, 2.5, "float"),
    "atr_len": (10, 60, "int"),
    "vol_ratio": (0.8, 2.0, "float"),
    "hold_bars": (1, 6, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df, settle_hour, push_atr, atr_len, vol_ratio, hold_bars):
    close = df["close"]
    ret = close.pct_change()

    tr = _true_range(df)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()

    is_settle = (df.index.hour == settle_hour)
    is_settle_s = pd.Series(is_settle, index=df.index)

    hour_of_day = pd.Series(df.index.hour, index=df.index)

    # volumen medio de la misma hora del día en las ultimas 20 sesiones.
    # aproximamos "sesion" por dia, usando ventana de 20 dias * 24 horas = 480 barras,
    # filtrando solo las barras de la misma hora dentro de esa ventana.
    vol = df["volume"]

    def _avg_same_hour(arr_vol, arr_hour, target_hour, lookback_bars=20 * 24):
        out = np.full(len(arr_vol), np.nan)
        for i in range(len(arr_vol)):
            lo = max(0, i - lookback_bars)
            mask = arr_hour[lo:i] == target_hour
            vals = arr_vol[lo:i][mask]
            if len(vals) > 0:
                out[i] = vals.mean()
        return out

    hour_arr = hour_of_day.values
    vol_arr = vol.values
    avg_hour_vol = np.full(len(df), np.nan)
    unique_hours = np.unique(hour_arr)
    for h in unique_hours:
        idx_h = np.where(hour_arr == h)[0]
        # para cada barra de esa hora, promedio de las hasta 20 anteriores ocurrencias de esa hora
        vals_h = vol_arr[idx_h]
        rolled = pd.Series(vals_h).shift(1).rolling(20, min_periods=1).mean().values
        avg_hour_vol[idx_h] = rolled

    avg_hour_vol = pd.Series(avg_hour_vol, index=df.index)

    push_threshold = push_atr * atr
    settle_push_down = (ret < 0) & (ret.abs() > (push_threshold / close.shift(1)))
    vol_confirm = vol > (vol_ratio * avg_hour_vol)

    settle_push_signal = is_settle_s & settle_push_down & vol_confirm

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["atr"] = atr
    out["is_settle"] = is_settle_s.astype(float)
    out["avg_hour_vol"] = avg_hour_vol
    out["vol_ratio_val"] = vol / avg_hour_vol
    out["push_threshold_pct"] = push_threshold / close.shift(1)
    out["settle_push_signal"] = settle_push_signal.astype(float)
    return out


def generate_signals(df, settle_hour, push_atr, atr_len, vol_ratio, hold_bars):
    ind = indicators(df, settle_hour, push_atr, atr_len, vol_ratio, hold_bars)
    settle_push_signal = ind["settle_push_signal"].astype(bool)
    is_settle = ind["is_settle"].astype(bool)

    entries = settle_push_signal.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.values)
    settle_idx_arr = np.flatnonzero(is_settle.values)

    for i in entry_idx:
        target = i + hold_bars
        # cierre forzoso si llega una nueva barra de settlement antes del plazo
        future_settles = settle_idx_arr[(settle_idx_arr > i) & (settle_idx_arr <= target)]
        if len(future_settles) > 0:
            exit_i = future_settles[0]
        else:
            exit_i = target
        if exit_i < n:
            exits.iloc[exit_i] = True
        else:
            exits.iloc[n - 1] = True

    return entries, exits