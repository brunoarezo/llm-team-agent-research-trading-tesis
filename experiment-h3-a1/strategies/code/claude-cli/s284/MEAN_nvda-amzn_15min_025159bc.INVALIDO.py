import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),      # lookback para media/desv del spread y para la vol de nvda
    "z_entry": (1.0, 3.0, "float"),   # umbral de dislocacion para entrar
    "z_exit": (0.0, 1.5, "float"),    # umbral de reversion para salir
    "k_atr": (0.5, 3.0, "float"),     # amplitud maxima (multiplos de su propia vol) para considerar "flujo, no informacion"
    "hold_max": (2, 20, "int"),       # barras maximas en posicion antes de forzar el cierre
}


def _prep(df_a, df_b, ventana):
    idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[idx]
    b = df_b.loc[idx]

    log_a = np.log(a["close"])
    log_b = np.log(b["close"])

    spread = log_a - log_b
    spread_mean = spread.rolling(ventana, min_periods=ventana).mean()
    spread_std = spread.rolling(ventana, min_periods=ventana).std(ddof=0)
    spread_std_safe = spread_std.replace(0.0, np.nan)
    zscore = (spread - spread_mean) / spread_std_safe

    ret_a = log_a.diff()
    vol_a = ret_a.rolling(ventana, min_periods=ventana).std(ddof=0)

    # sesion: posicion de la barra dentro del dia y si es la ultima del dia
    session_date = pd.Series(idx.normalize(), index=idx)
    grp = session_date.groupby(session_date)
    bar_pos = grp.cumcount()
    session_size = grp.transform("size")
    is_first_bar = bar_pos == 0
    is_last_bar = bar_pos == (session_size - 1)

    return idx, spread, spread_mean, spread_std, zscore, ret_a, vol_a, is_first_bar, is_last_bar


def indicators(df_a, df_b, ventana, z_entry, z_exit, k_atr, hold_max):
    (idx, spread, spread_mean, spread_std, zscore, ret_a, vol_a,
     is_first_bar, is_last_bar) = _prep(df_a, df_b, ventana)

    flow_ok = (ret_a.abs() <= (k_atr * vol_a)).fillna(False)

    out = pd.DataFrame(index=idx)
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["zscore"] = zscore
    out["ret_a"] = ret_a
    out["vol_a"] = vol_a
    out["flow_ok"] = flow_ok
    out["is_first_bar"] = is_first_bar
    out["is_last_bar"] = is_last_bar
    return out


def generate_signals(df_a, df_b, ventana, z_entry, z_exit, k_atr, hold_max):
    ind = indicators(df_a, df_b, ventana, z_entry, z_exit, k_atr, hold_max)

    z = ind["zscore"]
    flow_ok = ind["flow_ok"]
    not_first = ~ind["is_first_bar"]
    not_last = ~ind["is_last_bar"]

    raw_entry_long = ((z <= -z_entry) & flow_ok & not_first & not_last).fillna(False)
    raw_entry_short = ((z >= z_entry) & flow_ok & not_first & not_last).fillna(False)

    # salida forzada por tiempo maximo en posicion: version causal de "hold_max barras despues de entrar"
    forced_exit_long = raw_entry_long.shift(hold_max, fill_value=False)
    forced_exit_short = raw_entry_short.shift(hold_max, fill_value=False)

    raw_exit_long = ((z >= -z_exit) | forced_exit_long | ind["is_last_bar"]).fillna(False)
    raw_exit_short = ((z <= z_exit) | forced_exit_short | ind["is_last_bar"]).fillna(False)

    # exclusividad estricta entre las cuatro series
    entries_long = raw_entry_long
    entries_short = raw_entry_short & ~entries_long
    exits_long = raw_exit_long & ~entries_long & ~entries_short
    exits_short = raw_exit_short & ~entries_long & ~entries_short

    return entries_long, exits_long, entries_short, exits_short