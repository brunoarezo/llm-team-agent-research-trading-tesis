import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "stop_z": (3.0, 6.0, "float"),
    "hold_max": (10, 200, "int"),
}

_ATR_PERIOD = 14
_DISP_LOOKBACK = 100


def _true_range(df):
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def _atr(df, period=_ATR_PERIOD):
    tr = _true_range(df)
    return tr.rolling(window=period, min_periods=period).mean()


def _common_frames(df_a, df_b):
    idx = df_a.index.intersection(df_b.index)
    idx = idx.sort_values()
    a = df_a.reindex(idx)
    b = df_b.reindex(idx)
    return a, b, idx


def indicators(df_a, df_b, ventana, umbral_z=None, entry_z=None, exit_z=None, stop_z=None, hold_max=None):
    # NOTE: umbral_z no se usa; los parámetros reales son entry_z, exit_z,
    # stop_z, hold_max. Se acepta por compatibilidad de firma pero se ignora.
    a, b, idx = _common_frames(df_a, df_b)

    close_a = a["close"]
    close_b = b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    s = log_a - log_b

    mean_s = s.rolling(window=ventana, min_periods=ventana).mean()
    std_s = s.rolling(window=ventana, min_periods=ventana).std()
    z = (s - mean_s) / std_s

    atr_a = _atr(a)
    atr_b = _atr(b)
    rel_range_a = atr_a / close_a
    rel_range_b = atr_b / close_b
    disp = (rel_range_a - rel_range_b).abs()
    disp_median = disp.rolling(window=_DISP_LOOKBACK, min_periods=_DISP_LOOKBACK).median()
    filter_ok = disp <= disp_median

    out = pd.DataFrame(
        {
            "log_usdjpy": log_a,
            "log_usdchf": log_b,
            "spread": s,
            "spread_mean": mean_s,
            "spread_std": std_s,
            "zscore": z,
            "atr_usdjpy": atr_a,
            "atr_usdchf": atr_b,
            "rel_range_usdjpy": rel_range_a,
            "rel_range_usdchf": rel_range_b,
            "dispersion": disp,
            "dispersion_median": disp_median,
            "filter_ok": filter_ok,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, stop_z, hold_max):
    ind = indicators(df_a, df_b, ventana, entry_z=entry_z, exit_z=exit_z, stop_z=stop_z, hold_max=hold_max)

    idx = ind.index
    n = len(idx)

    z_vals = ind["zscore"].to_numpy(copy=True)
    filt_vals = ind["filter_ok"].to_numpy(copy=True)

    entradas_largo = [False] * n
    salidas_largo = [False] * n
    entradas_corto = [False] * n
    salidas_corto = [False] * n

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    entry_bar = -1
    hold_max_int = int(hold_max)

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            continue
        filt = bool(filt_vals[i]) if not (isinstance(filt_vals[i], float) and np.isnan(filt_vals[i])) else False

        if position == 0:
            if filt and zi < -entry_z:
                entradas_largo[i] = True
                position = 1
                entry_bar = i
            elif filt and zi > entry_z:
                entradas_corto[i] = True
                position = -1
                entry_bar = i

        elif position == 1:
            bars_held = i - entry_bar
            if (zi > -exit_z) or (zi <= -stop_z) or (bars_held >= hold_max_int):
                salidas_largo[i] = True
                position = 0
                entry_bar = -1

        elif position == -1:
            bars_held = i - entry_bar
            if (zi < exit_z) or (zi >= stop_z) or (bars_held >= hold_max_int):
                salidas_corto[i] = True
                position = 0
                entry_bar = -1

    entradas_largo = pd.Series(entradas_largo, index=idx, dtype=bool)
    salidas_largo = pd.Series(salidas_largo, index=idx, dtype=bool)
    entradas_corto = pd.Series(entradas_corto, index=idx, dtype=bool)
    salidas_corto = pd.Series(salidas_corto, index=idx, dtype=bool)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto