import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_len": (15, 120, "int"),      # ventana (en barras 4h) para la sigma del choque diario
    "z_in": (1.0, 3.0, "float"),    # umbral de choque estandarizado para entrar
    "hold_max": (4, 40, "int"),     # barras máximas en posición desde la entrada
    "stop_sigma": (1.0, 5.0, "float"),  # múltiplo de sigma de entrada para stop de continuación
}

_SESSION_BARS = 6  # 6 barras de 4h = 1 sesión de 24h; estructural, no es parámetro libre


def _align(df_a, df_b):
    idx = df_a.index.intersection(df_b.index)
    return df_a.loc[idx], df_b.loc[idx]


def indicators(df_a, df_b, z_len, z_in, hold_max, stop_sigma):
    a, b = _align(df_a, df_b)

    log_a = np.log(a["close"])
    log_b = np.log(b["close"])

    # Retorno de sesión (última sesión completa cerrada) de cada índice
    ret_a = log_a.diff(_SESSION_BARS)
    ret_b = log_b.diff(_SESSION_BARS)

    # Choque del día: diferencia de retornos de sesión (serie estacionaria por construcción)
    choque = ret_a - ret_b

    # Desviación típica del choque, medida solo con historia pasada (sin restar media larga)
    sigma = choque.rolling(window=z_len, min_periods=z_len).std()

    z = choque / sigma

    # Retorno de un solo bar del spread, usado para llevar la cuenta del P&L desde la entrada
    spread_ret_1bar = log_a.diff(1) - log_b.diff(1)

    out = pd.DataFrame(index=a.index)
    out["ret_a_sesion"] = ret_a
    out["ret_b_sesion"] = ret_b
    out["choque"] = choque
    out["sigma_choque"] = sigma
    out["z"] = z
    out["spread_ret_1bar"] = spread_ret_1bar
    return out


def generate_signals(df_a, df_b, z_len, z_in, hold_max, stop_sigma):
    ind = indicators(df_a, df_b, z_len, z_in, hold_max, stop_sigma)
    idx = ind.index
    n = len(idx)

    z = ind["z"]
    sigma = ind["sigma_choque"]
    spread_ret = ind["spread_ret_1bar"]

    raw_long = (z < -z_in)
    raw_short = (z > z_in)

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    position = 0          # 0 = plano, 1 = largo spread, -1 = corto spread
    entry_idx = None
    entry_sigma = None
    pnl = 0.0              # retorno acumulado del spread desde la entrada, con signo de la posición

    for t in range(n):
        just_exited = False

        if position != 0:
            r = spread_ret.iloc[t]
            if pd.isna(r):
                r = 0.0
            pnl += r if position == 1 else -r

            bars_held = t - entry_idx
            hit_stop = (
                entry_sigma is not None
                and not pd.isna(entry_sigma)
                and entry_sigma > 0
                and pnl < -stop_sigma * entry_sigma
            )
            reversion_done = pnl > 0
            time_out = bars_held >= hold_max

            if hit_stop or reversion_done or time_out:
                if position == 1:
                    exits_long[t] = True
                else:
                    exits_short[t] = True
                position = 0
                entry_idx = None
                entry_sigma = None
                pnl = 0.0
                just_exited = True

        if position == 0 and not just_exited and t > 0:
            prev_long = bool(raw_long.iloc[t - 1])
            prev_short = bool(raw_short.iloc[t - 1])

            if prev_long and not prev_short:
                entries_long[t] = True
                position = 1
                entry_idx = t
                entry_sigma = sigma.iloc[t - 1]
                pnl = 0.0
            elif prev_short and not prev_long:
                entries_short[t] = True
                position = -1
                entry_idx = t
                entry_sigma = sigma.iloc[t - 1]
                pnl = 0.0

    entries_long_s = pd.Series(entries_long, index=idx).reindex(df_a.index, fill_value=False)
    exits_long_s = pd.Series(exits_long, index=idx).reindex(df_a.index, fill_value=False)
    entries_short_s = pd.Series(entries_short, index=idx).reindex(df_a.index, fill_value=False)
    exits_short_s = pd.Series(exits_short, index=idx).reindex(df_a.index, fill_value=False)

    return entries_long_s, exits_long_s, entries_short_s, exits_short_s