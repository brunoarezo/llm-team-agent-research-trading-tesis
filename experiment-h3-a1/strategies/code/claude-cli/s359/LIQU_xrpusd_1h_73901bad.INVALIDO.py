import pandas as pd
import numpy as np

PARAM_SPACE = {
    "drop_pct": (0.02, 0.10, "float"),        # caida minima de la barra para considerar liquidacion forzada
    "vol_mult": (1.2, 4.0, "float"),          # multiplo de volumen medio para exigir actividad de tics desbordada
    "lookback_low": (20, 80, "int"),          # ventana para el minimo reciente que el lavado debe perforar
    "frac_absorb": (0.10, 0.50, "float"),     # fraccion del rango de la barra que el cierre debe recuperar (absorcion)
    "hold_max": (6, 72, "int"),               # barras maximas en posicion antes de salir por tiempo
}


def indicators(df, drop_pct, vol_mult, lookback_low, frac_absorb, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    bar_return = close.pct_change()
    vol_ma = volume.rolling(100, min_periods=20).mean()
    rolling_low = low.rolling(lookback_low, min_periods=lookback_low // 2).min()
    bar_range = (high - low).replace(0, np.nan)
    absorb_level = low + frac_absorb * bar_range
    sma_exit = close.rolling(24, min_periods=12).mean()

    out = pd.DataFrame(index=df.index)
    out["bar_return"] = bar_return
    out["vol_ma"] = vol_ma
    out["rolling_low"] = rolling_low
    out["absorb_level"] = absorb_level
    out["sma_exit"] = sma_exit
    return out


def generate_signals(df, drop_pct, vol_mult, lookback_low, frac_absorb, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ind = indicators(df, drop_pct, vol_mult, lookback_low, frac_absorb, hold_max)

    bar_return = ind["bar_return"]
    vol_ma = ind["vol_ma"]
    rolling_low = ind["rolling_low"]
    absorb_level = ind["absorb_level"]
    sma_exit = ind["sma_exit"]

    # Condiciones de la cascada de liquidacion forzada:
    cond_drop = bar_return < -drop_pct
    cond_vol = volume > (vol_mult * vol_ma)
    # el minimo de la barra actual iguala (o perfora) el minimo rolling de las ultimas N barras
    cond_new_low = low <= rolling_low
    cond_absorb = close > absorb_level

    raw_entry = cond_drop & cond_vol & cond_new_low & cond_absorb
    raw_entry = raw_entry.fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.values
    low_vals = low.values
    sma_vals = sma_exit.values
    raw_entry_vals = raw_entry.values

    in_position = False
    entry_low = np.nan
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            sma_i = sma_vals[i]
            above_sma = (not np.isnan(sma_i)) and (close_vals[i] > sma_i)
            invalidated = close_vals[i] < entry_low
            timed_out = bars_in_trade >= hold_max

            if above_sma or invalidated or timed_out:
                exits[i] = True
                in_position = False
                entry_low = np.nan
                bars_in_trade = 0
        else:
            if raw_entry_vals[i]:
                entries[i] = True
                in_position = True
                entry_low = low_vals[i]
                bars_in_trade = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits