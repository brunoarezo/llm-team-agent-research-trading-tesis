import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_lookback": (6, 24, "int"),
    "vol_regime_days": (30, 120, "int"),
    "gap_std_mult": (0.15, 0.6, "float"),
    "hold_bars": (2, 8, "int"),
    "daily_std_window": (10, 40, "int"),
}


def _session_position(index):
    """Posición de cada barra dentro de su sesión (día), 0 = primera barra."""
    day = index.normalize()
    day_arr = day.values
    pos = np.zeros(len(index), dtype=int)
    current = 0
    for i in range(len(index)):
        if i == 0 or day_arr[i] != day_arr[i - 1]:
            current = 0
        else:
            current += 1
        pos[i] = current
    return pd.Series(pos, index=index)


def indicators(df, vol_lookback, vol_regime_days, gap_std_mult, hold_bars, daily_std_window):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]

    session_pos = _session_position(df.index)

    # Rango realizado intradía (barra a barra) usado como proxy de volatilidad
    bar_range = (high - low).abs()
    realized_range = bar_range.rolling(vol_lookback, min_periods=vol_lookback).mean()

    # Barras aproximadas por día (asumiendo sesión de ~1h, se estima con
    # cuántas barras tiene el día típico) para construir la mediana "de los
    # últimos N días" sin usar información futura: usamos una ventana móvil
    # amplia sobre el propio realized_range como proxy de "mediana histórica".
    bars_per_regime_window = vol_regime_days * 6  # aprox. barras por día de sesión
    regime_median = realized_range.rolling(
        bars_per_regime_window, min_periods=vol_lookback
    ).median()

    quiet_regime = realized_range < regime_median

    # Cierre de la sesión previa: último close de la barra anterior a la
    # primera barra de la sesión actual (shift(1) normal, sin mirar futuro).
    prev_close = close.shift(1)

    # Desviación típica diaria de retornos, calculada sobre closes diarios
    # aproximados (resample a último close del día), reindexada hacia atrás
    # sin usar datos futuros (cada valor solo ve días ya cerrados).
    daily_close = close.resample("1D").last().dropna()
    daily_ret = daily_close.pct_change()
    daily_std = daily_ret.rolling(daily_std_window, min_periods=5).std()
    # Alinear el std diario (calculado con días ya completos, shift(1) para
    # asegurarnos de no usar el propio día en curso) a la resolución horaria.
    daily_std_shifted = daily_std.shift(1)
    daily_std_hourly = daily_std_shifted.reindex(df.index, method="ffill")

    # Hueco de apertura de la sesión respecto al cierre previo, en unidades
    # de desviación típica diaria.
    gap = (open_ - prev_close) / prev_close
    gap_in_std = gap / daily_std_hourly.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["session_pos"] = session_pos
    out["realized_range"] = realized_range
    out["regime_median"] = regime_median
    out["quiet_regime"] = quiet_regime.astype(float)
    out["prev_close"] = prev_close
    out["daily_std_hourly"] = daily_std_hourly
    out["gap"] = gap
    out["gap_in_std"] = gap_in_std
    return out


def generate_signals(df, vol_lookback, vol_regime_days, gap_std_mult, hold_bars, daily_std_window):
    ind = indicators(
        df,
        vol_lookback=vol_lookback,
        vol_regime_days=vol_regime_days,
        gap_std_mult=gap_std_mult,
        hold_bars=hold_bars,
        daily_std_window=daily_std_window,
    )

    close = df["close"]
    session_pos = ind["session_pos"]

    is_first_bar = session_pos == 0
    quiet = ind["quiet_regime"].astype(bool)
    bearish_gap = ind["gap_in_std"] < -gap_std_mult

    entries = is_first_bar & quiet & bearish_gap
    entries = entries.fillna(False)

    # Nivel de cierre previo a mantener en memoria mientras dura la operación,
    # y contador de barras transcurridas desde la entrada dentro de la misma
    # sesión (para forzar el cierre y no arrastrar exposición nocturna).
    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_active = False
    entry_prev_close = np.nan
    entry_session_pos = -1
    bars_since_entry = 0
    entries_arr = entries.values
    prev_close_arr = ind["prev_close"].values
    close_arr = close.values
    session_pos_arr = session_pos.values

    for i in range(n):
        if entry_active:
            bars_since_entry += 1
            same_session = session_pos_arr[i] > entry_session_pos
            recovered = (not np.isnan(entry_prev_close)) and close_arr[i] >= entry_prev_close
            forced_by_time = bars_since_entry >= hold_bars
            # Salida forzosa si empieza una nueva sesión (session_pos vuelve a 0)
            new_session_started = session_pos_arr[i] == 0

            if new_session_started:
                # Se debería haber cerrado ya en la barra anterior; forzamos
                # el cierre en la primera barra de la nueva sesión por si acaso.
                exits.iloc[i] = True
                entry_active = False
            elif recovered or forced_by_time:
                exits.iloc[i] = True
                entry_active = False

        if entries_arr[i] and not entry_active:
            entry_active = True
            entry_prev_close = prev_close_arr[i]
            entry_session_pos = session_pos_arr[i]
            bars_since_entry = 0

    return entries, exits