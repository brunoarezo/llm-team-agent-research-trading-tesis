import pandas as pd
import numpy as np
import math

# pct_lookback se fija como constante interna (no es un parámetro libre):
# ventana de barras de 4h sobre la que se calcula el percentil de volatilidad
# realizada. ~750 barras de 4h ~ 4-5 meses, suficiente para ubicar el régimen
# de volatilidad reciente sin ser un parámetro que cambie la forma de la señal.
PCT_LOOKBACK = 750

PARAM_SPACE = {
    "mom_len": (40, 260, "int"),
    "vol_window": (10, 80, "int"),
    "vol_pct_max": (0.4, 0.95, "float"),
    "trail_mult": (1.5, 6.0, "float"),
    "atr_len": (8, 60, "int"),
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


def indicators(df, mom_len, vol_window, vol_pct_max, trail_mult, atr_len):
    close = df["close"]

    # Momentum de la escala de acumulación: variación de precio vs mom_len barras atrás.
    mom = close - close.shift(mom_len)

    # Volatilidad realizada: desviación típica de log-retornos en vol_window barras.
    log_ret = np.log(close / close.shift(1))
    rv = log_ret.rolling(vol_window, min_periods=vol_window).std()

    # Percentil de rv dentro de las últimas PCT_LOOKBACK barras, usando solo
    # información pasada (ventana móvil, sin centrar).
    def _rolling_rank_last(x):
        if np.isnan(x[-1]):
            return np.nan
        valid = x[~np.isnan(x)]
        if len(valid) == 0:
            return np.nan
        return (valid <= x[-1]).sum() / len(valid)

    rv_pct = rv.rolling(PCT_LOOKBACK, min_periods=max(vol_window, 20)).apply(
        _rolling_rank_last, raw=True
    )

    # ATR para el trailing de salida.
    tr = _true_range(df)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()

    out = pd.DataFrame(
        {
            "mom": mom,
            "rv": rv,
            "rv_pct": rv_pct,
            "atr": atr,
        },
        index=df.index,
    )
    return out


def generate_signals(df, mom_len, vol_window, vol_pct_max, trail_mult, atr_len):
    ind = indicators(df, mom_len, vol_window, vol_pct_max, trail_mult, atr_len)
    close = df["close"]
    n = len(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    mom_pos = ind["mom"] > 0
    mom_neg = ind["mom"] < 0
    vol_ok = ind["rv_pct"] <= vol_pct_max
    atr = ind["atr"]

    in_position = False
    running_max_close = -np.inf

    close_vals = close.values
    mom_pos_vals = mom_pos.values
    mom_neg_vals = mom_neg.values
    vol_ok_vals = vol_ok.values
    atr_vals = atr.values

    valid_start = max(mom_len, vol_window, atr_len, 1)

    for t in range(n):
        if t < valid_start:
            continue

        if not in_position:
            cond_mom = bool(mom_pos_vals[t])
            cond_vol = bool(vol_ok_vals[t]) if not np.isnan(vol_ok_vals[t]) else False
            if cond_mom and cond_vol:
                entries.iat[t] = True
                in_position = True
                running_max_close = close_vals[t]
        else:
            running_max_close = max(running_max_close, close_vals[t])

            trail_stop = False
            if not np.isnan(atr_vals[t]):
                trail_level = running_max_close - trail_mult * atr_vals[t]
                if close_vals[t] < trail_level:
                    trail_stop = True

            invalidation = bool(mom_neg_vals[t]) if not np.isnan(mom_neg_vals[t]) else False

            if trail_stop or invalidation:
                exits.iat[t] = True
                in_position = False
                running_max_close = -np.inf

    return entries, exits