import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "entry_hour": (10, 15, "int"),      # hora (24h) de la barra de chequeo del arrastre intradía
    "k_sigma": (0.1, 2.0, "float"),     # múltiplo de sigma de sesión exigido al retorno acumulado
    "vol_n": (5, 60, "int"),            # nº de sesiones pasadas para estimar ambas volatilidades
    "stop_sigma": (0.5, 4.0, "float"),  # múltiplo de sigma de barra 30min para el stop
}


def _daily_frame(df):
    """Agrega por sesión (fecha) sin usar información futura de la sesión en curso."""
    dates = pd.Series(df.index.date, index=df.index)
    day_open = df.groupby(dates)["open"].transform("first")

    daily_open = df.groupby(dates)["open"].first()
    daily_close = df.groupby(dates)["close"].last()
    return dates, day_open, daily_open, daily_close


def indicators(df, entry_hour, k_sigma, vol_n, stop_sigma):
    idx = df.index
    dates, day_open, daily_open, daily_close = _daily_frame(df)

    # (a) retorno acumulado desde la apertura de la sesión de contado hasta la barra actual
    ret_intraday = df["close"] / day_open - 1.0

    # volatilidad "natural" del flujo: std de los retornos de sesión completos de las
    # últimas vol_n sesiones ANTERIORES (shift(1) antes del rolling => causal)
    session_ret = daily_close / daily_open - 1.0
    vol_sigma_daily = session_ret.shift(1).rolling(vol_n, min_periods=vol_n).std()

    # retorno "europeo / pre-apertura": apertura de hoy vs cierre de la sesión anterior
    prev_close = daily_close.shift(1)
    overnight_ret_daily = daily_open / prev_close - 1.0

    vol_sigma = dates.map(vol_sigma_daily)
    overnight_ret = dates.map(overnight_ret_daily)

    # volatilidad de retornos de barra de 30min de las últimas vol_n sesiones (causal:
    # shift(1) antes del rolling excluye la barra actual del propio cálculo)
    bars_per_day = int(round(pd.Series(idx.date).value_counts().median()))
    bars_per_day = max(bars_per_day, 1)
    bar_window = max(vol_n * bars_per_day, bars_per_day)
    bar_ret = df["close"].pct_change()
    bar_vol = bar_ret.shift(1).rolling(bar_window, min_periods=bar_window).std()

    is_entry_hour = (idx.hour == entry_hour) & (idx.minute == 0)

    out = pd.DataFrame(index=idx)
    out["ret_intraday"] = ret_intraday
    out["vol_sigma"] = vol_sigma.astype(float)
    out["threshold"] = k_sigma * out["vol_sigma"]
    out["overnight_ret"] = overnight_ret.astype(float)
    out["bar_vol"] = bar_vol
    out["is_entry_hour"] = is_entry_hour
    return out


def generate_signals(df, entry_hour, k_sigma, vol_n, stop_sigma):
    ind = indicators(df, entry_hour, k_sigma, vol_n, stop_sigma)
    idx = df.index
    n = len(df)

    entries = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    is_signal_bar = (
        ind["is_entry_hour"].to_numpy()
        & (ind["ret_intraday"] > ind["threshold"]).to_numpy()
        & (ind["overnight_ret"] > 0.0).to_numpy()
        & ind["vol_sigma"].notna().to_numpy()
        & ind["overnight_ret"].notna().to_numpy()
        & ind["bar_vol"].notna().to_numpy()
    )

    dates = idx.date
    open_arr = df["open"].to_numpy()
    low_arr = df["low"].to_numpy()
    bar_vol_arr = ind["bar_vol"].to_numpy()

    i = 0
    while i < n:
        j = i
        while j < n and dates[j] == dates[i]:
            j += 1
        day_start, day_end = i, j  # sesión = [day_start, day_end)

        sig_pos = -1
        for p in range(day_start, day_end):
            if is_signal_bar[p]:
                sig_pos = p
                break

        if sig_pos != -1 and sig_pos + 1 < day_end:
            entry_pos = sig_pos + 1  # entrada en la apertura de la barra siguiente
            entry_price = open_arr[entry_pos]
            sigma_at_signal = bar_vol_arr[sig_pos]
            stop_level = entry_price - stop_sigma * sigma_at_signal * entry_price

            entries.iloc[entry_pos] = True

            exit_pos = day_end - 1  # por defecto: última barra de la sesión
            for q in range(entry_pos, day_end):
                if low_arr[q] <= stop_level:
                    exit_pos = q
                    break
            exits.iloc[exit_pos] = True

        i = j

    return entries, exits