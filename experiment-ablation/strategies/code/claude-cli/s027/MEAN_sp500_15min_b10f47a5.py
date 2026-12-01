import pandas as pd
import numpy as np
import math

# ---------------------------------------------------------------------------
# Reversión de sobreextensión intradía en el S&P 500 tras cierre europeo
# ---------------------------------------------------------------------------
PARAM_SPACE = {
    "k": (0.5, 2.0, "float"),          # multiplicador de la desviación típica de retornos intradía
    "n_vol_std": (10, 40, "int"),      # nº de días para promediar la volatilidad intradía de referencia
    "n_vol_avg": (10, 30, "int"),      # nº de ocurrencias (mismo horario) para la media de volumen
    "vol_mult": (0.8, 2.0, "float"),   # múltiplo de esa media de volumen exigido para validar la barra
    "n_bars_stop": (8, 30, "int"),     # barras de 15min máximas en posición sin recuperación (stop temporal)
}


def indicators(df, k, n_vol_std, n_vol_avg, vol_mult, n_bars_stop):
    idx = df.index
    dates = idx.normalize()
    dates_s = pd.Series(dates, index=idx)

    # Open de la sesión ET (primer open del día), conocido desde la apertura y
    # propagado al resto de barras del mismo día -> no usa información futura.
    session_open = df.groupby(dates)["open"].transform("first")

    # Retorno acumulado desde la apertura de la sesión hasta la barra actual.
    cum_ret = (df["close"] - session_open) / session_open

    # Retorno barra a barra dentro de cada sesión (se anula el salto entre sesiones).
    is_first_of_day = dates_s != dates_s.shift(1)
    bar_ret = df["close"].pct_change()
    bar_ret = bar_ret.mask(is_first_of_day, np.nan)

    # Desviación típica intradía por día, promediada sobre los últimos n_vol_std
    # días y desplazada un día (shift(1)) para no usar la volatilidad del propio
    # día (aún incompleta) como referencia -> sin look-ahead.
    daily_std = bar_ret.groupby(dates_s).std()
    daily_std_avg = daily_std.rolling(
        n_vol_std, min_periods=max(3, n_vol_std // 2)
    ).mean().shift(1)
    std_ref = dates_s.map(daily_std_avg)

    # Posición del cierre dentro del rango high-low de la barra.
    bar_range = (df["high"] - df["low"]).replace(0, np.nan)
    close_pos_in_range = (df["close"] - df["low"]) / bar_range

    # Volumen medio de barras del mismo horario, usando solo ocurrencias pasadas
    # (shift(1) dentro de cada grupo horario antes del rolling) -> sin look-ahead.
    vol_avg_same_time = (
        df["volume"]
        .groupby(idx.time)
        .transform(lambda s: s.shift(1).rolling(
            n_vol_avg, min_periods=max(3, n_vol_avg // 2)
        ).mean())
    )

    # Punto medio de la sesión calculado de forma expansiva (solo con lo visto
    # hasta la barra actual) -> evita usar el high/low final de la sesión.
    running_high = df.groupby(dates)["high"].cummax()
    running_low = df.groupby(dates)["low"].cummin()
    session_mid = (running_high + running_low) / 2.0

    out = pd.DataFrame({
        "session_open": session_open,
        "cum_ret": cum_ret,
        "std_ref": std_ref,
        "close_pos_in_range": close_pos_in_range,
        "vol_avg_same_time": vol_avg_same_time,
        "session_mid": session_mid,
    }, index=idx)
    return out


def generate_signals(df, k, n_vol_std, n_vol_avg, vol_mult, n_bars_stop):
    ind = indicators(df, k, n_vol_std, n_vol_avg, vol_mult, n_bars_stop)
    idx = df.index
    dates = idx.normalize()

    t_start = pd.Timestamp("11:30").time()
    t_end = pd.Timestamp("12:30").time()
    t_close = pd.Timestamp("15:45").time()

    entry_window = pd.Series(
        [t_start <= t <= t_end for t in idx.time], index=idx
    )
    is_last_bar_before_close = pd.Series(
        [t >= t_close for t in idx.time], index=idx
    )

    close_below_session_open = df["close"] < ind["session_open"]
    ret_condition = ind["cum_ret"] < (-k * ind["std_ref"])
    lower_third = ind["close_pos_in_range"] <= (1.0 / 3.0)
    vol_condition = df["volume"] > (vol_mult * ind["vol_avg_same_time"])

    entries = (
        entry_window
        & close_below_session_open
        & ret_condition
        & lower_third
        & vol_condition
    ).fillna(False)

    recovered_mid = (df["close"] >= ind["session_mid"]).fillna(False)

    # Gestión de la salida: recuperación del mid de sesión, cierre de la sesión
    # o stop temporal tras n_bars_stop barras sin recuperación. Se simula la
    # posición barra a barra usando solo información pasada/presente.
    dates_arr = dates.values
    entries_arr = entries.to_numpy()
    recovered_arr = recovered_mid.to_numpy()
    last_bar_arr = is_last_bar_before_close.to_numpy()

    n = len(idx)
    exits_arr = np.zeros(n, dtype=bool)
    position_open = False
    day_of_entry = None
    counter = 0

    for i in range(n):
        d = dates_arr[i]
        if position_open and d != day_of_entry:
            position_open = False
            counter = 0

        if position_open:
            counter += 1
            exit_now = bool(
                recovered_arr[i] or last_bar_arr[i] or (counter >= n_bars_stop)
            )
            exits_arr[i] = exit_now
            if exit_now:
                position_open = False
                counter = 0

        if entries_arr[i] and not position_open:
            position_open = True
            day_of_entry = d
            counter = 0

    exits = pd.Series(exits_arr, index=idx)

    return entries, exits