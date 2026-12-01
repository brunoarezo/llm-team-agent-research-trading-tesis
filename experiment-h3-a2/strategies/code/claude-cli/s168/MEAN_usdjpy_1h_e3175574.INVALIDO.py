import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (10, 60, "int"),       # ventana (en barras horarias) para la sigma de retornos
    "trend_n": (50, 300, "int"),    # ventana de la media estructural de tendencia (filtro anti-caída)
    "entry_k": (0.5, 3.0, "float"), # umbral de choque anómalo en unidades de sigma
    "hold_bars": (2, 12, "int"),    # barras que se mantiene la posición tras entrar
    "stop_k": (0.5, 3.0, "float"),  # distancia del stop, en sigmas, bajo el mínimo de la barra de entrada
}

_MIN_DAYS_HIST = 20  # historial mínimo (días) para poder estimar la hora de rollover; constante, no es parámetro libre


def _compute_core(df, atr_n, trend_n):
    idx = df.index
    date = idx.normalize()
    hour = idx.hour

    close = df["close"]
    open_ = df["open"]
    low = df["low"]
    volume = df["volume"]

    # --- Volatilidad horaria: usa solo barras ESTRICTAMENTE anteriores a la actual ---
    hourly_ret = np.log(close / close.shift(1))
    sigma = hourly_ret.rolling(window=atr_n, min_periods=atr_n).std().shift(1)

    # --- Retorno de la propia barra (ya cerrada) ---
    r_roll = np.log(close / open_)
    e = r_roll / sigma

    # --- Filtro de tendencia estructural: media larga, no reactiva al shock de una sola barra ---
    trend_ma = close.rolling(window=trend_n, min_periods=trend_n).mean()

    # --- Detección de la "hora de rollover": la hora del día con menor volumen medio,
    #     calculado exclusivamente con la muestra PREVIA expandida (nunca con el día actual) ---
    vol_frame = pd.DataFrame(
        {"date": date, "hour": hour, "volume": volume.values}, index=idx
    )
    pivot_vol = vol_frame.pivot_table(index="date", columns="hour", values="volume", aggfunc="mean")

    # expanding().mean() incluiría el día actual; el shift(1) sobre el índice de DÍAS lo excluye,
    # de modo que la hora de rollover de hoy se decide solo con información de días anteriores.
    expanding_mean = pivot_vol.expanding(min_periods=_MIN_DAYS_HIST).mean().shift(1)

    def _row_argmin_hour(row):
        if row.notna().any():
            return row.idxmin()
        return np.nan

    rollover_hour_by_day = expanding_mean.apply(_row_argmin_hour, axis=1)

    date_series = pd.Series(date, index=idx)
    hour_series = pd.Series(hour, index=idx)
    rollover_hour_of_day = date_series.map(rollover_hour_by_day)
    is_rollover = (hour_series == rollover_hour_of_day).astype(int)

    return r_roll, sigma, e, trend_ma, rollover_hour_of_day, is_rollover, low


def indicators(df, atr_n, trend_n, entry_k, hold_bars, stop_k):
    r_roll, sigma, e, trend_ma, rollover_hour_of_day, is_rollover, low = _compute_core(
        df, atr_n, trend_n
    )

    entry_threshold = pd.Series(-float(entry_k), index=df.index)
    stop_level_proxy = low - stop_k * sigma
    hold_bars_col = pd.Series(float(hold_bars), index=df.index)

    out = pd.DataFrame(
        {
            "r_roll": r_roll,
            "sigma": sigma,
            "e": e,
            "entry_threshold": entry_threshold,
            "trend_ma": trend_ma,
            "stop_level_proxy": stop_level_proxy,
            "rollover_hour_of_day": rollover_hour_of_day,
            "is_rollover": is_rollover,
            "hold_bars": hold_bars_col,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_n, trend_n, entry_k, hold_bars, stop_k):
    r_roll, sigma, e, trend_ma, rollover_hour_of_day, is_rollover, low = _compute_core(
        df, atr_n, trend_n
    )
    close = df["close"]

    # Condiciones NO contradictorias:
    # - "trend_ma" es una media ESTRUCTURAL larga (trend_n grande), no se mueve por el shock
    #   de una sola barra de rollover, así que puede convivir con un e muy negativo en esa barra.
    # - Solo exige tendencia de fondo alcista/lateral; el desplome puntual es el disparador.
    raw_entry = (is_rollover == 1) & (e <= -entry_k) & (close > trend_ma)
    raw_entry = raw_entry.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    low_vals = low.values
    sigma_vals = sigma.values
    raw_entry_vals = raw_entry.values

    in_position = False
    stop_level = -np.inf
    exit_target_i = -1

    for i in range(n):
        if in_position:
            stop_hit = close_vals[i] < stop_level
            time_hit = i >= exit_target_i
            if stop_hit or time_hit:
                exits.iloc[i] = True
                in_position = False
            continue

        if raw_entry_vals[i]:
            s = sigma_vals[i]
            if np.isnan(s):
                continue
            entries.iloc[i] = True
            in_position = True
            stop_level = low_vals[i] - stop_k * s
            exit_target_i = i + int(hold_bars)

    # Si el histórico termina con una posición abierta, se cierra en la última barra disponible
    if in_position:
        exits.iloc[n - 1] = True

    return entries, exits