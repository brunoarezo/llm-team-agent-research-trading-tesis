import numpy as np
import pandas as pd

PARAM_SPACE = {
    "q": (0.5, 3.0, "float"),
    "vol_lookback": (10, 40, "int"),
    "m": (2, 8, "int"),
    "tp_sigma": (0.3, 2.0, "float"),
    "sl_sigma": (0.5, 2.5, "float"),
}


def _fixing_bar_return(df):
    # Retorno de la barra de 30min cuyo cierre coincide con las 16:00
    # de Londres (16:00 UTC en horario de invierno). Esa barra cubre
    # 15:30-16:00 y su índice representa el instante de apertura.
    ret = df["close"] / df["open"] - 1.0
    is_fixing_bar = df.index.hour.values == 15
    is_fixing_bar &= df.index.minute.values == 30
    return ret, pd.Series(is_fixing_bar, index=df.index)


def indicators(df, q, vol_lookback, m, tp_sigma, sl_sigma):
    close = df["close"]
    open_ = df["open"]

    bar_ret = close / open_ - 1.0

    # Desviacion tipica de retornos de 30min de los ultimos N dias.
    # Con barras de 30min, 20 dias de sesion (~23h de mercado FX) equivalen
    # aproximadamente a vol_lookback * 48 barras; usamos una ventana en
    # barras para que sea causal y no dependa de calendario.
    bars_per_day = 48
    window_bars = int(vol_lookback * bars_per_day)
    window_bars = max(window_bars, 20)
    roll_std = bar_ret.rolling(window_bars, min_periods=window_bars // 2).std()

    _, is_fixing_bar = _fixing_bar_return(df)

    # Retorno de la barra de fixing, propagado solo en esa barra (NaN en el resto).
    fixing_ret = bar_ret.where(is_fixing_bar)

    # z-score del retorno de la barra de fixing respecto a su propia
    # volatilidad historica (causal, usa std hasta la barra actual inclusive).
    fixing_z = fixing_ret / roll_std.replace(0.0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["bar_ret"] = bar_ret
    out["roll_std"] = roll_std
    out["is_fixing_bar"] = is_fixing_bar.astype(float)
    out["fixing_ret"] = fixing_ret
    out["fixing_z"] = fixing_z
    return out


def generate_signals(df, q, vol_lookback, m, tp_sigma, sl_sigma):
    ind = indicators(df, q, vol_lookback, m, tp_sigma, sl_sigma)
    n = len(df)

    is_fixing_bar = ind["is_fixing_bar"].astype(bool).to_numpy()
    fixing_z = ind["fixing_z"].to_numpy()
    roll_std = ind["roll_std"].to_numpy()
    close = df["close"].to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    # Señal de entrada: en la barra siguiente a la barra de fixing,
    # si el retorno de esa barra de fixing fue < -q * sigma.
    trigger = np.zeros(n, dtype=bool)
    for i in range(n):
        if is_fixing_bar[i] and not np.isnan(fixing_z[i]) and fixing_z[i] < -q:
            trigger[i] = True

    # La entrada real ocurre en la barra siguiente (apertura de la barra
    # posterior al fixing), usando solo información conocida al cierre de i.
    entry_idx = np.zeros(n, dtype=bool)
    for i in range(n - 1):
        if trigger[i]:
            entry_idx[i + 1] = True
    entries = entry_idx

    # Gestion de salidas: para cada entrada, recorrer hacia adelante hasta
    # m barras o hasta que se cumplan las condiciones de take-profit/stop-loss.
    in_position = False
    entry_price = np.nan
    entry_sigma = np.nan
    bars_held = 0
    entry_pos = -1

    for i in range(n):
        if in_position:
            bars_held += 1
            sigma = entry_sigma if not np.isnan(entry_sigma) and entry_sigma > 0 else np.nan
            if not np.isnan(sigma) and sigma > 0:
                move = (close[i] / entry_price - 1.0) / sigma
            else:
                move = 0.0

            hit_tp = move >= tp_sigma
            hit_sl = move <= -sl_sigma
            time_up = bars_held >= m

            if hit_tp or hit_sl or time_up:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                entry_sigma = np.nan
                bars_held = 0
                entry_pos = -1

        if entries[i] and not in_position:
            in_position = True
            entry_price = close[i]
            # sigma de referencia: la volatilidad de 30min vigente en el
            # momento de la entrada (calculada de forma causal).
            entry_sigma = roll_std[i] if not np.isnan(roll_std[i]) else np.nan
            bars_held = 0
            entry_pos = i

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s