import pandas as pd
import numpy as np

PARAM_SPACE = {
    "recovery_window": (2, 8, "int"),      # barras (15min) permitidas entre el barrido y la recuperación
    "range_lookback": (10, 40, "int"),     # sesiones para la mediana del rango asiático
    "vol_lookback": (10, 40, "int"),       # sesiones para la mediana de volumen por franja horaria
    "vol_mult": (1.0, 3.0, "float"),       # múltiplo exigido sobre la mediana de volumen
    "target_frac": (0.3, 0.7, "float"),    # fracción del rango asiático usada como objetivo
}

ASIAN_START_HOUR = 0
ASIAN_END_HOUR = 7      # rango asiático: horas [0,7)
LONDON_START_HOUR = 7   # búsqueda de barrido: horas [7,13)
LONDON_END_HOUR = 13
TIME_EXIT_HOUR = 16     # cierre forzoso al llegar a esta hora


def _session_context(df, range_lookback, vol_lookback):
    idx = df.index
    day = idx.normalize().to_numpy()
    hour = idx.hour.to_numpy()

    high = df["high"].to_numpy()
    low = df["low"].to_numpy()
    volume = df["volume"].to_numpy()

    asian_mask = hour < ASIAN_END_HOUR
    tmp = pd.DataFrame({"day": day, "high": high, "low": low})
    asian_only = tmp.loc[asian_mask]
    asian_agg = asian_only.groupby("day").agg(a_high=("high", "max"), a_low=("low", "min"))

    day_series = pd.Series(day)
    asian_high = day_series.map(asian_agg["a_high"]).to_numpy(dtype=float)
    asian_low = day_series.map(asian_agg["a_low"]).to_numpy(dtype=float)
    # Antes de que termine la ventana asiática (hora < 7) el rango del día aun no
    # esta cerrado: no se expone (evita usar informacion futura del propio dia).
    asian_high = np.where(hour < ASIAN_END_HOUR, np.nan, asian_high)
    asian_low = np.where(hour < ASIAN_END_HOUR, np.nan, asian_low)
    asian_range = asian_high - asian_low

    # Mediana del rango asiatico de las N sesiones PREVIAS (shift(1) excluye el dia actual).
    min_p_range = max(5, range_lookback // 2)
    daily_range = (asian_agg["a_high"] - asian_agg["a_low"])
    range_median_daily = daily_range.shift(1).rolling(range_lookback, min_periods=min_p_range).median()
    range_median = day_series.map(range_median_daily).to_numpy(dtype=float)
    range_median = np.where(hour < ASIAN_END_HOUR, np.nan, range_median)

    # Mediana de volumen de tics para la MISMA franja horaria, de las N sesiones PREVIAS.
    min_p_vol = max(5, vol_lookback // 2)
    tod = idx.hour.to_numpy() * 100 + idx.minute.to_numpy()
    vol_df = pd.DataFrame({"tod": tod, "volume": volume})
    vol_median = vol_df.groupby("tod")["volume"].transform(
        lambda s: s.shift(1).rolling(vol_lookback, min_periods=min_p_vol).median()
    ).to_numpy(dtype=float)

    return {
        "day": day,
        "hour": hour,
        "high": high,
        "low": low,
        "close": df["close"].to_numpy(),
        "volume": volume,
        "asian_high": asian_high,
        "asian_low": asian_low,
        "asian_range": asian_range,
        "range_median": range_median,
        "vol_median": vol_median,
    }


def indicators(df, recovery_window, range_lookback, vol_lookback, vol_mult, target_frac):
    ctx = _session_context(df, range_lookback, vol_lookback)

    target_level = ctx["asian_low"] + target_frac * ctx["asian_range"]
    vol_threshold = vol_mult * ctx["vol_median"]
    # recovery_window no interviene en el calculo de indicadores continuos (solo
    # gobierna la ventana temporal de la maquina de estados secuencial), pero se
    # declara igualmente para cumplir el contrato de firma.
    _ = recovery_window

    out = pd.DataFrame(
        {
            "asian_high": ctx["asian_high"],
            "asian_low": ctx["asian_low"],
            "asian_range": ctx["asian_range"],
            "asian_range_median": ctx["range_median"],
            "vol_median_tod": ctx["vol_median"],
            "vol_threshold": vol_threshold,
            "target_level": target_level,
        },
        index=df.index,
    )
    return out


def generate_signals(df, recovery_window, range_lookback, vol_lookback, vol_mult, target_frac):
    n = len(df)
    ctx = _session_context(df, range_lookback, vol_lookback)

    day = ctx["day"]
    hour = ctx["hour"]
    high = ctx["high"]
    low = ctx["low"]
    close = ctx["close"]
    volume = ctx["volume"]
    asian_low = ctx["asian_low"]
    asian_range = ctx["asian_range"]
    range_median = ctx["range_median"]
    vol_median = ctx["vol_median"]
    target_level_arr = asian_low + target_frac * asian_range

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    current_day = None
    day_traded = False

    sweep_active = False
    sweep_bar_idx = -1
    sweep_low = np.nan

    position_open = False
    entry_stop_level = np.nan
    entry_target_level = np.nan
    entry_day = None

    for i in range(n):
        d = day[i]
        h = hour[i]

        if d != current_day:
            current_day = d
            day_traded = False
            sweep_active = False
            sweep_bar_idx = -1
            sweep_low = np.nan

        # --- Gestion de la posicion abierta (usa solo datos de la barra actual) ---
        if position_open:
            c = close[i]
            hi = high[i]
            exit_now = (
                (c < entry_stop_level)
                or (hi >= entry_target_level)
                or (d == entry_day and h >= TIME_EXIT_HOUR)
            )
            if exit_now:
                exits[i] = True
                position_open = False
            continue

        if day_traded:
            continue

        a_low = asian_low[i]

        # --- Ya hay un barrido activo esperando recuperacion ---
        if sweep_active:
            bars_since = i - sweep_bar_idx
            if bars_since > recovery_window:
                sweep_active = False  # ruptura genuina, no fue barrido de stops
            elif not np.isnan(a_low) and close[i] > a_low:
                entries[i] = True
                position_open = True
                day_traded = True
                entry_stop_level = sweep_low
                entry_target_level = target_level_arr[i]
                entry_day = d
                sweep_active = False
            continue

        # --- Busqueda de un nuevo barrido, solo en la ventana de Londres ---
        if LONDON_START_HOUR <= h < LONDON_END_HOUR and not np.isnan(a_low):
            if low[i] < a_low:
                r_med = range_median[i]
                v_med = vol_median[i]
                a_range = asian_range[i]
                if (
                    not np.isnan(r_med)
                    and not np.isnan(v_med)
                    and a_range < r_med
                    and volume[i] > vol_mult * v_med
                ):
                    sweep_active = True
                    sweep_bar_idx = i
                    sweep_low = low[i]

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s