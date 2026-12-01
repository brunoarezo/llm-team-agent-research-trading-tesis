import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_len": (20, 180, "int"),
    "z_entry": (0.5, 2.5, "float"),
    "hold_bars": (2, 10, "int"),
    "take_frac": (0.3, 1.2, "float"),
    "vol_cap": (1.2, 3.5, "float"),
}

# Ventana fija (no es parámetro libre porque no altera señales de forma
# independiente de z_len; se fija en un valor razonable dentro del rango
# sugerido por la idea para medir la volatilidad relativa del diferencial).
_VOL_LEN = 40


def _session_day(index):
    return pd.Series(index.date, index=index)


def _overnight_returns(df):
    """Para cada barra, calcula el retorno nocturno de esa pata si la barra
    es la primera del día de negociación; NaN en el resto. Usa solo
    información disponible hasta el close de la barra anterior (última del
    día anterior) y el open de la barra actual: nada futuro."""
    day = _session_day(df.index)
    is_first = day.ne(day.shift(1))
    log_open = np.log(df["open"])
    log_close_prev = np.log(df["close"]).shift(1)
    r_on = log_open - log_close_prev
    r_on = r_on.where(is_first)
    return r_on, is_first


def indicators(df_a, df_b, z_len, z_entry, hold_bars, take_frac, vol_cap):
    idx = df_a.index.intersection(df_b.index)
    df_a = df_a.loc[idx]
    df_b = df_b.loc[idx]

    r_on_a, is_first = _overnight_returns(df_a)
    r_on_b, _ = _overnight_returns(df_b)

    # Diferencial de hueco nocturno (solo definido en la primera barra del día)
    d = r_on_a - r_on_b

    # Serie de "d" solo en las primeras barras del día, para construir el
    # z-score usando únicamente observaciones diarias pasadas (sin fuga).
    d_daily = d.where(is_first)
    d_daily_ffill_count = d_daily.notna().astype(int)

    # Para el z-score usamos solo los valores de d en días de negociación
    # anteriores (shift(1) sobre la serie compactada por día) -> aproximamos
    # con expanding sobre la propia serie ya que fuera de la primera barra
    # d_daily es NaN y no participa en rolling si usamos min_periods correcto
    # vía un ffill retardado: construimos la serie diaria "pura" y la
    # reindexamos hacia adelante con shift para evitar look-ahead.
    d_values_only = d_daily.dropna()
    mean_series = d_values_only.rolling(z_len, min_periods=z_len).mean().shift(1)
    std_series = d_values_only.rolling(z_len, min_periods=z_len).std(ddof=0).shift(1)

    mean_full = mean_series.reindex(df_a.index)
    std_full = std_series.reindex(df_a.index)
    # Propagar el último valor diario conocido (calculado con datos hasta el
    # día anterior) hacia las barras intradía del mismo día, sin usar nada
    # del futuro: ffill es seguro aquí porque el valor ya corresponde a
    # "hasta ayer".
    mean_full = mean_full.ffill()
    std_full = std_full.ffill()

    z = (d - mean_full) / std_full.replace(0, np.nan)
    z = z.where(is_first)
    z = z.ffill().where(is_first).reindex(df_a.index)
    # z solo tiene valor válido en la primera barra; lo propagamos como
    # "z del día en curso" para poder comparar en esa misma barra.
    z_day = z.ffill()

    # Retorno diario del diferencial entre pata A y B (close-to-close) para
    # medir la volatilidad relativa del diferencial, usando solo pasado.
    ret_a = np.log(df_a["close"]).diff()
    ret_b = np.log(df_b["close"]).diff()
    diff_ret = ret_a - ret_b
    vol_roll = diff_ret.rolling(_VOL_LEN, min_periods=_VOL_LEN).std(ddof=0)
    vol_median_hist = vol_roll.expanding(min_periods=_VOL_LEN).median().shift(1)
    vol_ratio = (vol_roll.shift(1)) / vol_median_hist.replace(0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["r_on_a"] = r_on_a
    out["r_on_b"] = r_on_b
    out["d"] = d
    out["d_day"] = d.where(is_first).ffill()
    out["mean_d"] = mean_full
    out["std_d"] = std_full
    out["z"] = z_day
    out["is_first_bar"] = is_first
    out["vol_ratio"] = vol_ratio
    out["day"] = _session_day(df_a.index)
    return out


def generate_signals(df_a, df_b, z_len, z_entry, hold_bars, take_frac, vol_cap):
    ind = indicators(df_a, df_b, z_len, z_entry, hold_bars, take_frac, vol_cap)
    idx = ind.index
    n = len(idx)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    is_first = ind["is_first_bar"].values
    z = ind["z"].values
    vol_ratio = ind["vol_ratio"].values
    d_day = ind["d_day"].values
    day = ind["day"].values

    r_on_a = ind["r_on_a"].values
    r_on_b = ind["r_on_b"].values

    # Acumulado del diferencial intradía relativo a la apertura de la
    # primera barra del día (close_a/open_a_dia - close_b/open_b_dia),
    # usado para evaluar take_frac sin mirar al futuro.
    log_close_a = np.log(df_a["close"].reindex(idx).values)
    log_close_b = np.log(df_b["close"].reindex(idx).values)

    regime_ok = np.where(np.isnan(vol_ratio), False, vol_ratio <= vol_cap)

    position = 0  # 0 flat, 1 long spread, -1 short spread
    entry_bar_idx = -1
    entry_log_a = np.nan
    entry_log_b = np.nan
    entry_d = np.nan
    current_day = None

    for i in range(n):
        if is_first[i]:
            current_day = day[i]
            # Al iniciar un nuevo día de negociación nunca hay posición
            # overnight (se cierra siempre al final de la sesión anterior).
            position = 0
            entry_bar_idx = -1

            if regime_ok[i] and not math.isnan(z[i]):
                if z[i] <= -z_entry:
                    entries_long[idx[i]] = True
                    position = 1
                    entry_bar_idx = i
                    entry_log_a = log_close_a[i]
                    entry_log_b = log_close_b[i]
                    entry_d = d_day[i]
                elif z[i] >= z_entry:
                    entries_short[idx[i]] = True
                    position = -1
                    entry_bar_idx = i
                    entry_log_a = log_close_a[i]
                    entry_log_b = log_close_b[i]
                    entry_d = d_day[i]
            continue

        # Misma sesión: día en curso
        is_last_bar_of_day = (i == n - 1) or (day[i + 1] != current_day)

        if position != 0:
            bars_since_entry = i - entry_bar_idx
            progressed = (log_close_a[i] - entry_log_a) - (log_close_b[i] - entry_log_b)

            recovered = False
            if not math.isnan(entry_d) and entry_d != 0:
                if position == 1:
                    # entry_d negativo (spread barato); se recupera si
                    # progressed sube hacia 0 al menos take_frac * |entry_d|
                    recovered = progressed >= take_frac * (-entry_d)
                else:
                    # entry_d positivo; se recupera si progressed baja
                    recovered = progressed <= -take_frac * entry_d

            time_exit = bars_since_entry >= hold_bars
            force_exit = is_last_bar_of_day

            if recovered or time_exit or force_exit:
                if position == 1:
                    exits_long[idx[i]] = True
                else:
                    exits_short[idx[i]] = True
                position = 0
                entry_bar_idx = -1

    # Garantizar exclusividad estricta por seguridad adicional
    both_long = entries_long & exits_long
    entries_long = entries_long & ~both_long
    both_short = entries_short & exits_short
    entries_short = entries_short & ~both_short

    return entries_long, exits_long, entries_short, exits_short