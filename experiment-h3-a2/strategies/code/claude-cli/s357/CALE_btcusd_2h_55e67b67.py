import numpy as np
import pandas as pd

PARAM_SPACE = {
    "N_act": (5, 60, "int"),      # dias de historia para la actividad (tics) por hora
    "N_vol": (5, 60, "int"),      # ventana para la desviacion de retornos
    "k": (0.5, 3.0, "float"),     # multiplicador del umbral de desplazamiento
    "N_tend": (10, 100, "int"),   # ventana de la media de tendencia
    "hold_bars": (2, 8, "int"),   # barras de 2h que se mantiene la posicion
}


def _hour_activity_tables(df, N_act):
    """
    Construye, sin usar informacion futura, dos tablas indexadas por dia y hora:
      - hour_roll_mean: media rodante (N_act dias anteriores, EXCLUYE el dia actual)
        del volumen de tics para cada hora.
      - day_median: mediana, para cada dia, de las 12 medias rodantes por hora
        (calculadas solo con historia pasada).
    Devuelve ambos valores ya re-mapeados a la forma original de df (un valor
    por barra), como arrays numpy nuevos (no vistas de solo lectura).
    """
    day = df.index.normalize()
    hour = df.index.hour
    vol = df["volume"].astype(float)

    # pivote dia x hora (una observacion por combinacion, 12 horas/dia en barras de 2h)
    pivot_vol = vol.groupby([day, hour]).mean().unstack()

    min_p = max(2, N_act // 2)
    # shift(1) excluye el dia actual: solo se usa historia pasada
    hour_roll_mean = pivot_vol.shift(1).rolling(window=N_act, min_periods=min_p).mean()

    day_median = hour_roll_mean.median(axis=1)

    idx = pd.MultiIndex.from_arrays([day, hour])
    stacked = hour_roll_mean.stack()
    hour_avg_mapped = stacked.reindex(idx).to_numpy(copy=True)
    day_med_mapped = day_median.reindex(day).to_numpy(copy=True)

    return hour_avg_mapped, day_med_mapped


def indicators(df, N_act, N_vol, k, N_tend, hold_bars):
    close = df["close"].astype(float)

    ret = close.pct_change()
    # desvest calculada SOLO con barras pasadas (excluye la barra actual)
    std_prev = ret.shift(1).rolling(window=N_vol, min_periods=max(2, N_vol // 2)).std()

    sma_trend = close.rolling(window=N_tend, min_periods=max(2, N_tend // 2)).mean()

    volume = df["volume"].astype(float)
    hour_avg_vol, day_median_vol = _hour_activity_tables(df, N_act)

    hour_avg_vol = pd.Series(hour_avg_vol, index=df.index)
    day_median_vol = pd.Series(day_median_vol, index=df.index)

    is_low_activity = (hour_avg_vol < day_median_vol).astype(float)
    volume_below_hour_avg = (volume < hour_avg_vol).astype(float)

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["std_prev"] = std_prev
    out["sma_trend"] = sma_trend
    out["hour_avg_vol"] = hour_avg_vol
    out["day_median_vol"] = day_median_vol
    out["is_low_activity"] = is_low_activity
    out["volume_below_hour_avg"] = volume_below_hour_avg
    out["hold_bars_param"] = float(hold_bars)  # expuesto solo para trazabilidad del parametro

    return out


def generate_signals(df, N_act, N_vol, k, N_tend, hold_bars):
    ind = indicators(df, N_act, N_vol, k, N_tend, hold_bars)

    close = df["close"].astype(float)

    cond_a = ind["ret"] < (-k * ind["std_prev"])
    cond_b = ind["volume_below_hour_avg"] > 0.5
    cond_c = close > ind["sma_trend"]
    cond_low_activity = ind["is_low_activity"] > 0.5

    raw_entries = cond_low_activity & cond_a & cond_b & cond_c
    raw_entries = raw_entries.fillna(False)

    n = len(df)
    entries_in = raw_entries.to_numpy(copy=True)
    close_arr = close.to_numpy(copy=True)
    std_arr = ind["std_prev"].to_numpy(copy=True)

    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    position_open = False
    entry_idx = -1
    entry_price = 0.0
    entry_std = np.nan

    for i in range(n):
        if position_open:
            bars_held = i - entry_idx
            cum_ret = close_arr[i] / entry_price - 1.0
            profit_target_hit = (not np.isnan(entry_std)) and (cum_ret > 2.0 * k * entry_std)
            if bars_held >= hold_bars or profit_target_hit:
                exits_out[i] = True
                position_open = False

        if (not position_open) and entries_in[i]:
            entries_out[i] = True
            position_open = True
            entry_idx = i
            entry_price = close_arr[i]
            entry_std = std_arr[i]

    # si queda una posicion abierta al final de la serie, se cierra en la ultima barra
    if position_open and n > 0:
        exits_out[n - 1] = True

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)

    return entries, exits