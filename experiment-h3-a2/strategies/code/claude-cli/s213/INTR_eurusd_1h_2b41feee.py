import numpy as np
import pandas as pd

PARAM_SPACE = {
    "fix_hour": (10, 23, "int"),
    "disp_z": (0.25, 2.5, "float"),
    "vol_n": (10, 60, "int"),
    "hold_bars": (1, 8, "int"),
    "stop_atr": (0.3, 3.0, "float"),
}


def indicators(df, fix_hour, disp_z, vol_n, hold_bars, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    logc = np.log(close)
    log_ret = logc.diff()

    # Ventana de fijación fija de 1 barra horaria (la propia barra fix_hour
    # frente a la barra anterior): desplazamiento crudo de la ventana.
    disp = logc - logc.shift(1)

    # Volatilidad reciente propia de cada hora, en retornos log de 1h.
    sigma = log_ret.rolling(vol_n, min_periods=vol_n).std()

    # Desplazamiento acumulado del día hasta la barra actual, frente a la
    # primera barra de la sesión (solo usa barras ya ocurridas: la primera
    # barra del día siempre precede o coincide con la barra actual).
    day = df.index.normalize()
    first_close_of_day = logc.groupby(day).transform("first")
    daily_disp = logc - first_close_of_day

    # z-score del desplazamiento de la ventana.
    zscore = disp / sigma.replace(0.0, np.nan)

    # Mediana de largo plazo de sigma, para detectar sesiones "muertas".
    vol_med_n = 500
    sigma_median = sigma.rolling(vol_med_n, min_periods=max(vol_n, 20)).median()

    # ATR(14) causal sobre 1h.
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    atr14 = tr.rolling(14, min_periods=14).mean()

    out = pd.DataFrame(
        {
            "disp": disp,
            "sigma": sigma,
            "zscore": zscore,
            "daily_disp": daily_disp,
            "sigma_median": sigma_median,
            "atr14": atr14,
        },
        index=df.index,
    )
    return out


def generate_signals(df, fix_hour, disp_z, vol_n, hold_bars, stop_atr):
    ind = indicators(df, fix_hour, disp_z, vol_n, hold_bars, stop_atr)

    vol_floor = 0.5    # sigma debe superar esta fracción de su mediana
    take_frac = 0.5    # objetivo: recuperar esta fracción del desplazamiento

    is_fix_hour = df.index.hour == fix_hour
    cond_disp = ind["zscore"] < -disp_z            # flujo anómalo a la baja
    cond_no_trend = ind["daily_disp"] <= 0          # no es continuación alcista
    cond_vol_alive = ind["sigma"] > (vol_floor * ind["sigma_median"])  # sesión viva

    raw_entry = (is_fix_hour & cond_disp & cond_no_trend & cond_vol_alive).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].to_numpy()
    atr = ind["atr14"].to_numpy()
    disp_vals = ind["disp"].to_numpy()
    cond_vals = raw_entry.to_numpy()

    n = len(df)
    in_position = False
    entry_idx = -1
    entry_price = np.nan
    entry_disp_abs = np.nan

    for i in range(n):
        if not in_position:
            if cond_vals[i] and not np.isnan(atr[i]):
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_price = close[i]
                entry_disp_abs = abs(disp_vals[i])
        else:
            bars_held = i - entry_idx
            stop_price = entry_price - stop_atr * atr[entry_idx]
            take_price = entry_price + take_frac * entry_disp_abs

            hit_stop = close[i] <= stop_price
            hit_take = close[i] >= take_price
            time_exit = bars_held >= hold_bars

            if hit_stop or hit_take or time_exit:
                exits.iloc[i] = True
                in_position = False

    return entries, exits