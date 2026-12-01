import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "session_window": (30, 120, "int"),   # sesiones (dias) usadas para fijar horas de baja actividad y acumular la deriva
    "n_quiet_bars": (1, 6, "int"),        # numero de horas del dia consideradas "de baja actividad"
    "ma_period": (50, 200, "int"),        # media movil de filtro de tendencia sobre el cierre
    "atr_period": (20, 100, "int"),       # periodo del ATR usado para el stop
    "atr_mult": (0.5, 3.0, "float"),      # multiplo de ATR para el stop de perdida abierta
}


def _quiet_hour_mask(df, session_window, n_quiet_bars):
    """
    Para cada barra determina si su hora-del-dia pertenece al grupo de las
    n_quiet_bars horas de menor volumen mediano, calculado con una ventana
    movil de session_window dias y desplazado un dia completo hacia atras
    para no usar informacion del propio dia en curso (sin look-ahead).
    """
    idx = df.index
    dates = idx.normalize()
    hours = idx.hour

    vol = pd.Series(df["volume"].values,
                     index=pd.MultiIndex.from_arrays([dates, hours]))
    vol_pivot = vol.groupby(level=[0, 1]).first().unstack(level=1)
    vol_pivot = vol_pivot.sort_index()

    min_p = max(5, session_window // 3)
    hist_median = vol_pivot.rolling(window=session_window,
                                     min_periods=min_p).median().shift(1)

    rank = hist_median.rank(axis=1, method="first")
    quiet_table = (rank <= n_quiet_bars).fillna(False)

    quiet_lookup = quiet_table.stack()
    mask_vals = quiet_lookup.reindex(
        pd.MultiIndex.from_arrays([dates, hours])
    ).fillna(False).values

    return pd.Series(mask_vals, index=idx)


def _atr(df, atr_period):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    return tr.rolling(window=atr_period, min_periods=atr_period).mean()


def indicators(df, session_window, n_quiet_bars, ma_period, atr_period, atr_mult):
    close = df["close"]

    quiet_mask = _quiet_hour_mask(df, session_window, n_quiet_bars)

    ret = close.pct_change()
    quiet_return = ret.where(quiet_mask, 0.0)

    drift_window = session_window * 24
    drift = quiet_return.rolling(
        window=drift_window, min_periods=drift_window // 2
    ).sum()

    ma = close.rolling(window=ma_period, min_periods=ma_period).mean()
    atr = _atr(df, atr_period)

    out = pd.DataFrame(index=df.index)
    out["quiet_mask"] = quiet_mask.astype(float)
    out["drift"] = drift
    out["ma"] = ma
    out["atr"] = atr
    out["stop_level"] = close - atr_mult * atr
    return out


def generate_signals(df, session_window, n_quiet_bars, ma_period, atr_period, atr_mult):
    ind = indicators(df, session_window, n_quiet_bars, ma_period, atr_period, atr_mult)

    close = df["close"]
    drift = ind["drift"]
    ma = ind["ma"]
    atr = ind["atr"]

    trend_ok = (drift > 0) & (close > ma)
    trend_broken = (drift <= 0) | (close < ma)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_v = close.values
    trend_ok_v = trend_ok.values
    trend_broken_v = trend_broken.values
    atr_v = atr.values

    in_pos = False
    entry_price = np.nan

    for i in range(n):
        if not in_pos:
            if trend_ok_v[i]:
                entries[i] = True
                in_pos = True
                entry_price = close_v[i]
        else:
            stop_hit = False
            a = atr_v[i]
            if not np.isnan(a):
                stop_hit = close_v[i] <= entry_price - atr_mult * a
            if trend_broken_v[i] or stop_hit:
                exits[i] = True
                in_pos = False
                entry_price = np.nan

    return pd.Series(entries, index=df.index), pd.Series(exits, index=df.index)