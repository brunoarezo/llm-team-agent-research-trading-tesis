import numpy as np
import pandas as pd

PARAM_SPACE = {
    "mag_k": (0.3, 2.5, "float"),
    "fix_win": (10, 60, "int"),
    "hold_bars": (1, 4, "int"),
    "tp_atr": (0.3, 2.5, "float"),
    "sl_atr": (0.3, 2.5, "float"),
}

# Constantes estructurales (no son parámetros libres, son propiedades del
# calendario/instrumento, no se optimizan):
#   - Se asume índice de tiempo en UTC (convención habitual de los datasets
#     de forex intradía). La fijación de Tokio son las 09:55 hora local
#     (UTC+9) => 00:55 UTC. La barra horaria que contiene ese instante es la
#     que cierra a las 01:00 UTC.
TOKYO_FIX_HOUR_UTC = 1
ATR_PERIOD = 14


def _atr(df, period):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(period, min_periods=period).mean()


def indicators(df, mag_k, fix_win, hold_bars, tp_atr, sl_atr):
    close = df["close"]
    ret = close.pct_change()

    is_fix_bar = pd.Series(df.index.hour == TOKYO_FIX_HOUR_UTC, index=df.index)

    # Serie reducida solo con los retornos de la barra de fijación de cada
    # sesión, para poder calcular la desviación típica "de esa misma hora"
    # en las últimas fix_win sesiones. shift(1) excluye la sesión actual
    # (solo se usa historia pasada). Después se reindexa/ffill sobre todas
    # las barras: ffill solo propaga valores YA conocidos hacia adelante,
    # no introduce información futura.
    fix_bar_ret = ret[is_fix_bar]
    min_p = max(5, fix_win // 3)
    fix_std_hist = fix_bar_ret.rolling(fix_win, min_periods=min_p).std().shift(1)
    fix_ret_std = fix_std_hist.reindex(df.index).ffill()

    atr = _atr(df, ATR_PERIOD)
    price_chg_3 = close - close.shift(3)

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["is_fix_bar"] = is_fix_bar
    out["fix_ret_std"] = fix_ret_std
    out["mag_ratio"] = ret / fix_ret_std.replace(0.0, np.nan)
    out["atr"] = atr
    out["price_chg_3"] = price_chg_3
    out["not_counter_move"] = price_chg_3 > (-0.5 * atr)
    return out


def generate_signals(df, mag_k, fix_win, hold_bars, tp_atr, sl_atr):
    ind = indicators(df, mag_k, fix_win, hold_bars, tp_atr, sl_atr)
    close = df["close"]
    n = len(df)

    is_fix_bar = ind["is_fix_bar"]
    ret = ind["ret"]
    fix_ret_std = ind["fix_ret_std"]
    atr = ind["atr"]
    not_counter_move = ind["not_counter_move"]

    cond_magnitude = (ret > 0) & (ret > mag_k * fix_ret_std)
    raw_entry = (
        is_fix_bar
        & cond_magnitude
        & not_counter_move
        & fix_ret_std.notna()
        & atr.notna()
    )

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    close_vals = close.values
    atr_vals = atr.values
    raw_entry_vals = raw_entry.values

    pos_open = False
    entry_price = np.nan
    entry_atr = np.nan
    entry_i = -1

    for i in range(n):
        if not pos_open:
            if raw_entry_vals[i]:
                entries_arr[i] = True
                pos_open = True
                entry_price = close_vals[i]
                entry_atr = atr_vals[i]
                entry_i = i
        else:
            bars_held = i - entry_i
            hit_tp = close_vals[i] >= entry_price + tp_atr * entry_atr
            hit_sl = close_vals[i] <= entry_price - sl_atr * entry_atr
            time_exit = bars_held >= hold_bars
            if hit_tp or hit_sl or time_exit:
                exits_arr[i] = True
                pos_open = False
                entry_price = np.nan
                entry_atr = np.nan
                entry_i = -1

    if pos_open:
        exits_arr[n - 1] = True

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits