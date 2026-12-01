import pandas as pd
import numpy as np

PARAM_SPACE = {
    "q": (0.10, 0.50, "float"),
    "k": (0.5, 1.5, "float"),
    "n_med": (10, 40, "int"),
    "hold_bars": (3, 12, "int"),
    "stop_k": (0.1, 1.0, "float"),
}


def _asia_window_values(df, q, k, n_med):
    """
    Para cada barra calcula, usando SOLO información ya cerrada y disponible
    en ese instante, los valores de la ventana asiática (00:00-06:00 UTC)
    del día en curso, publicados recién en la barra de 07:00 UTC de ese
    mismo día (primera barra plenamente europea). Ninguna barra ve su propio
    día en curso antes de que la ventana asiática de ese día haya cerrado.
    """
    idx = df.index
    hours = idx.hour
    days = idx.normalize()

    high = df["high"]
    low = df["low"]
    close = df["close"]

    is_asia = (hours >= 0) & (hours < 6)

    day_codes, _ = pd.factorize(days)
    day_series = pd.Series(day_codes, index=idx)

    tmp = pd.DataFrame(
        {
            "day": day_series,
            "high": high,
            "low": low,
            "close": close,
            "is_asia": is_asia,
        }
    )

    asia_high = tmp["high"].where(tmp["is_asia"])
    asia_low = tmp["low"].where(tmp["is_asia"])
    asia_close = tmp["close"].where(tmp["is_asia"])

    # Agregados por día calendario, usando solo barras marcadas como asiáticas.
    grp_high = asia_high.groupby(tmp["day"]).max()
    grp_low = asia_low.groupby(tmp["day"]).min()
    # close_asia = cierre de la última barra asiática (hora 05:00 UTC) del día.
    last_asia_close = asia_close.groupby(tmp["day"]).last()

    max_asia_by_day = tmp["day"].map(grp_high)
    min_asia_by_day = tmp["day"].map(grp_low)
    close_asia_by_day = tmp["day"].map(last_asia_close)

    max_asia_by_day.index = idx
    min_asia_by_day.index = idx
    close_asia_by_day.index = idx

    range_asia_by_day = max_asia_by_day - min_asia_by_day

    # Estos valores del día "current" solo deben quedar visibles a partir de
    # la barra 07:00 UTC de ESE MISMO día (primera barra plenamente europea,
    # una vez la ventana 00:00-06:00 ya cerró). Antes de esa hora, y durante
    # toda la ventana asiática misma, no deben usarse: se sustituyen por el
    # valor del día ANTERIOR (shift de un día completo), que sí quedó
    # totalmente publicado hace horas.
    max_asia_prev = max_asia_by_day.groupby(days).transform("first")
    # Construimos series por día único para poder desplazar correctamente.
    unique_days = pd.Series(grp_high.index)
    max_prev_by_day = grp_high.shift(1)
    min_prev_by_day = grp_low.shift(1)
    close_prev_by_day = last_asia_close.shift(1)
    range_prev_by_day = max_prev_by_day - min_prev_by_day

    max_prev_mapped = tmp["day"].map(max_prev_by_day)
    min_prev_mapped = tmp["day"].map(min_prev_by_day)
    close_prev_mapped = tmp["day"].map(close_prev_by_day)
    range_prev_mapped = tmp["day"].map(range_prev_by_day)
    max_prev_mapped.index = idx
    min_prev_mapped.index = idx
    close_prev_mapped.index = idx
    range_prev_mapped.index = idx

    # A partir de las 07:00 UTC (inclusive) del día actual, los valores del
    # día actual ya están completamente formados (ventana 00:00-06:00
    # cerrada) y pueden publicarse; antes de eso se usa el valor del día
    # anterior (ya disponible desde su propia hora 06:00 UTC).
    published_hour = 7
    use_current = hours >= published_hour

    max_asia = np.where(use_current, max_asia_by_day.values, max_prev_mapped.values)
    min_asia = np.where(use_current, min_asia_by_day.values, min_prev_mapped.values)
    close_asia = np.where(use_current, close_asia_by_day.values, close_prev_mapped.values)
    range_asia = np.where(use_current, range_asia_by_day.values, range_prev_mapped.values)

    max_asia = pd.Series(max_asia, index=idx)
    min_asia = pd.Series(min_asia, index=idx)
    close_asia = pd.Series(close_asia, index=idx)
    range_asia = pd.Series(range_asia, index=idx)

    # Mediana de rango asiático de los n_med días PREVIOS al día publicado
    # (excluye el rango del propio día en curso: solo compara contra
    # historia ya cerrada), calculada sobre la serie de rangos por día
    # desplazada un día.
    range_by_day_series = range_prev_by_day  # ya es rango del día anterior a cada día
    median_range_prev = range_by_day_series.shift(1).rolling(
        window=n_med, min_periods=n_med
    ).median()
    median_range_mapped = tmp["day"].map(median_range_prev)
    median_range_mapped.index = idx
    median_range = np.where(use_current, median_range_mapped.values,
                             tmp["day"].map(median_range_prev.shift(0)).values)
    # Para las barras previas a las 07:00, usamos la mediana correspondiente
    # al día anterior publicado (misma lógica de desplazamiento que el resto).
    median_prev_mapped = tmp["day"].map(median_range_prev.shift(1))
    median_prev_mapped.index = idx
    median_range = np.where(use_current, median_range_mapped.values, median_prev_mapped.values)
    median_range = pd.Series(median_range, index=idx)

    mid_asia = min_asia + 0.5 * range_asia
    threshold_close = min_asia + q * range_asia
    stop_level = min_asia - PARAM_SPACE_STOP_PLACEHOLDER if False else None

    return max_asia, min_asia, close_asia, range_asia, median_range, mid_asia, threshold_close


def indicators(df, q, k, n_med, hold_bars, stop_k):
    (max_asia, min_asia, close_asia, range_asia, median_range,
     mid_asia, threshold_close) = _asia_window_values(df, q, k, n_med)

    stop_level = min_asia - stop_k * range_asia
    range_ok = range_asia >= k * median_range

    out = pd.DataFrame(index=df.index)
    out["max_asia"] = max_asia
    out["min_asia"] = min_asia
    out["close_asia"] = close_asia
    out["range_asia"] = range_asia
    out["median_range"] = median_range
    out["mid_asia"] = mid_asia
    out["threshold_close"] = threshold_close
    out["stop_level"] = stop_level
    out["range_ok"] = range_ok.astype(float)
    return out


def generate_signals(df, q, k, n_med, hold_bars, stop_k):
    ind = indicators(df, q, k, n_med, hold_bars, stop_k)
    idx = df.index
    hours = idx.hour

    close = df["close"]

    # La señal de entrada solo puede evaluarse en la barra que abre a las
    # 07:00 UTC (primera barra plenamente europea, ventana asiática ya
    # cerrada) y usa exclusivamente valores ya publicados (barras cerradas
    # anteriores a la actual, ver _asia_window_values).
    is_london_open_bar = hours == 7

    cond_low_close = ind["close_asia"] <= ind["threshold_close"]
    cond_range = ind["range_ok"] >= 1.0
    valid = ind[["max_asia", "min_asia", "close_asia", "range_asia", "median_range"]].notna().all(axis=1)

    entries = is_london_open_bar & cond_low_close & cond_range & valid
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=idx)

    entry_positions = np.where(entries.values)[0]
    mid_vals = ind["mid_asia"].values
    stop_vals = ind["stop_level"].values
    close_vals = close.values

    for pos in entry_positions:
        target = mid_vals[pos]
        stop = stop_vals[pos]
        if np.isnan(target) or np.isnan(stop):
            continue
        max_pos = min(pos + hold_bars, n - 1)
        exit_pos = None
        for j in range(pos + 1, max_pos + 1):
            c = close_vals[j]
            if np.isnan(c):
                continue
            if c >= target:
                exit_pos = j
                break
            if c < stop:
                exit_pos = j
                break
        if exit_pos is None:
            exit_pos = max_pos
        exits.iloc[exit_pos] = True

    return entries, exits