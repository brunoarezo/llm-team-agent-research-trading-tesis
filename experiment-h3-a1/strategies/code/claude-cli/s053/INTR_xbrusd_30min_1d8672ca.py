import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_ini": (6, 20, "int"),     # hora local del dataset en que arranca el solape Londres-NY
    "k": (1.0, 3.0, "float"),       # múltiplo de volumen sobre la media histórica de la ventana
    "d": (5, 30, "int"),            # nº de ocurrencias previas de la ventana usadas para la media
    "hold_bars": (2, 20, "int"),    # nº de barras de 30min que se mantiene la posición
}


def _compute(df, hora_ini, k, d, hold_bars):
    idx = df.index
    total_min = idx.hour * 60 + idx.minute
    start_min = int(hora_ini) * 60
    end_min = start_min + 120  # ventana fija de 2 horas = 4 barras de 30min

    in_window = (total_min >= start_min) & (total_min < end_min)
    in_window = pd.Series(in_window, index=idx)
    is_close = pd.Series(total_min == (end_min - 30), index=idx)

    grp = pd.Series(idx.date, index=idx)

    open_ = df["open"].astype(float)
    close = df["close"].astype(float)
    low = df["low"].astype(float)
    vol = df["volume"].astype(float)

    # --- volumen acumulado dentro de la ventana (causal: 0 antes/entre ventanas, crece durante ella) ---
    vol_in_window = vol.where(in_window, 0.0)
    window_volume = vol_in_window.groupby(grp).cumsum()

    # --- retorno corriente de la ventana, expuesto solo desde que la ventana ha empezado ---
    on_or_after_start = (in_window.astype(int).groupby(grp).cummax() > 0)
    open_in_window = open_.where(in_window)
    open_first_full = open_in_window.groupby(grp).transform("first")
    window_open_ref = open_first_full.where(on_or_after_start)
    window_return = (close - window_open_ref) / window_open_ref.replace(0.0, np.nan)

    # --- mínimo corriente de la ventana, forward-filleado el resto del día una vez cerrada ---
    low_in_window = low.where(in_window)
    running_low_min = low_in_window.groupby(grp).cummin()
    low_min_signal = running_low_min.groupby(grp).ffill()

    # --- volumen de la ventana ya cerrada, una vez por día, y su media de los últimos d días previos ---
    vol_at_close = window_volume.where(is_close)
    occ = vol_at_close.dropna()
    avg_prior_occ = occ.rolling(int(d), min_periods=int(d)).mean().shift(1)
    avg_prior_vol = pd.Series(np.nan, index=idx)
    avg_prior_vol.loc[occ.index] = avg_prior_occ.values

    ret_at_close = window_return.where(is_close)

    vol_ratio = pd.Series(np.nan, index=idx)
    valid = is_close & avg_prior_vol.notna() & (avg_prior_vol > 0)
    vol_ratio.loc[valid] = vol_at_close.loc[valid] / avg_prior_vol.loc[valid]

    return {
        "in_window": in_window,
        "is_close": is_close,
        "window_volume": window_volume,
        "window_return": window_return,
        "low_min_signal": low_min_signal,
        "avg_prior_vol": avg_prior_vol,
        "vol_at_close": vol_at_close,
        "ret_at_close": ret_at_close,
        "vol_ratio": vol_ratio,
    }


def indicators(df, hora_ini, k, d, hold_bars):
    c = _compute(df, hora_ini, k, d, hold_bars)
    out = pd.DataFrame(index=df.index)
    out["window_volume"] = c["window_volume"]
    out["window_return"] = c["window_return"]
    out["low_min_signal"] = c["low_min_signal"]
    out["avg_prior_vol"] = c["avg_prior_vol"]
    out["vol_ratio"] = c["vol_ratio"]
    return out


def generate_signals(df, hora_ini, k, d, hold_bars):
    c = _compute(df, hora_ini, k, d, hold_bars)

    is_close = c["is_close"]
    vol_at_close = c["vol_at_close"]
    avg_prior_vol = c["avg_prior_vol"]
    ret_at_close = c["ret_at_close"]

    cond_vol = is_close & avg_prior_vol.notna() & (vol_at_close >= k * avg_prior_vol)
    cond_ret = is_close & ret_at_close.notna() & (ret_at_close > 0)
    signal_at_close = (cond_vol & cond_ret).fillna(False)

    # Entrada en la primera barra posterior a la ventana ya cerrada.
    entries = signal_at_close.shift(1).fillna(False).astype(bool)

    hold_bars_i = int(hold_bars)
    # Salida por tiempo: hold_bars barras de 30min después de la entrada.
    exit_by_time = entries.shift(hold_bars_i).fillna(False).astype(bool)

    # Salida anticipada: cierre por debajo del mínimo de la ventana que originó la entrada,
    # activa solo mientras la posición sigue dentro de su horizonte de hold_bars.
    entries_int = entries.astype(int)
    in_trade = entries_int.rolling(hold_bars_i, min_periods=1).sum().gt(0)
    close = df["close"].astype(float)
    low_min_signal = c["low_min_signal"]
    stop_condition = in_trade & low_min_signal.notna() & (close < low_min_signal)

    exits = (exit_by_time | stop_condition).fillna(False).astype(bool)

    return entries, exits