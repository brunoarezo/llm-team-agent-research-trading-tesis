import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_window": (10, 80, "int"),
    "exp_mult": (1.2, 3.0, "float"),
    "cap_mult": (0.5, 2.0, "float"),
    "conf_frac": (0.3, 0.9, "float"),
    "hold_max": (2, 16, "int"),
}

# Parámetros fijos no libres (no cambian con el optimizador):
_CLOSE_POS = 0.3   # tercio bajo del rango de la barra de capitulación
_SL_MULT = 1.5      # stop en ATR bajo el mínimo de la barra de entrada


def indicators(df_a, df_b, vol_window, exp_mult, cap_mult, conf_frac, hold_max):
    high_a = df_a["high"]
    low_a = df_a["low"]
    close_a = df_a["close"]
    prev_close_a = close_a.shift(1)

    tr = pd.concat(
        [
            high_a - low_a,
            (high_a - prev_close_a).abs(),
            (low_a - prev_close_a).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr_norm = tr.rolling(vol_window, min_periods=vol_window).mean()
    tr_fast = tr.rolling(3, min_periods=3).mean()

    ret_a = close_a.pct_change()
    ret_b = df_b["close"].pct_change()

    bar_range = (high_a - low_a).replace(0, np.nan)
    close_pos_a = (close_a - low_a) / bar_range

    expansion = tr > exp_mult * atr_norm
    cap_down = (ret_a < 0) & (ret_a.abs() > cap_mult * atr_norm / close_a.shift(1))
    low_close = close_pos_a < _CLOSE_POS
    cross_confirm = (ret_b < 0) & (ret_b.abs() > conf_frac * ret_a.abs())

    raw_long_trigger = expansion & cap_down & low_close & cross_confirm

    out = pd.DataFrame(
        {
            "tr": tr,
            "atr_norm": atr_norm,
            "tr_fast": tr_fast,
            "ret_a": ret_a,
            "ret_b": ret_b,
            "close_pos_a": close_pos_a,
            "expansion": expansion,
            "cap_down": cap_down,
            "low_close": low_close,
            "cross_confirm": cross_confirm,
            "raw_long_trigger": raw_long_trigger,
            "low_a": low_a,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, vol_window, exp_mult, cap_mult, conf_frac, hold_max):
    ind = indicators(df_a, df_b, vol_window, exp_mult, cap_mult, conf_frac, hold_max)

    n = len(df_a)
    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    # Señal de entrada evaluada en shift(1): la decisión de la barra t se basa
    # en información completa de la barra t-1 (nunca de la propia barra t).
    trigger = ind["raw_long_trigger"].shift(1).fillna(False).to_numpy()
    atr_norm = ind["atr_norm"].shift(1).to_numpy()
    tr_fast = ind["tr_fast"].shift(1).to_numpy()
    entry_low_ref = ind["low_a"].shift(1).to_numpy()
    close_a = df_a["close"].to_numpy()

    in_position = False
    bars_in_trade = 0
    entry_low = np.nan
    entry_atr = np.nan

    for i in range(n):
        if not in_position:
            if trigger[i] and not np.isnan(atr_norm[i]):
                entries_long[i] = True
                in_position = True
                bars_in_trade = 0
                entry_low = entry_low_ref[i]
                entry_atr = atr_norm[i]
        else:
            bars_in_trade += 1
            vol_normalized = (not np.isnan(tr_fast[i])) and (not np.isnan(atr_norm[i])) and (tr_fast[i] < atr_norm[i])
            time_stop = bars_in_trade >= hold_max
            hard_stop = (not np.isnan(entry_low)) and (not np.isnan(entry_atr)) and (
                close_a[i] < entry_low - _SL_MULT * entry_atr
            )

            if vol_normalized or time_stop or hard_stop:
                exits_long[i] = True
                in_position = False
                bars_in_trade = 0
                entry_low = np.nan
                entry_atr = np.nan

    entries_long = pd.Series(entries_long, index=df_a.index)
    exits_long = pd.Series(exits_long, index=df_a.index)
    entries_short = pd.Series(entries_short, index=df_a.index)
    exits_short = pd.Series(exits_short, index=df_a.index)

    return entries_long, exits_long, entries_short, exits_short