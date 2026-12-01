import pandas as pd
import numpy as np

PARAM_SPACE = {
    "w": (10, 60, "int"),      # numero de sesiones nocturnas cerradas para estimar sigma
    "z": (0.5, 3.0, "float"),  # umbral de entrada en unidades de sigma
    "m": (0.3, 3.0, "float"),  # objetivo de beneficio anticipado en unidades de sigma
    "s": (0.3, 3.0, "float"),  # stop de proteccion en unidades de sigma
}


def _night_reversion_core(df, w, z, m, s):
    """Calcula, sin usar informacion futura, N (retorno de la sesion nocturna
    cerrada), sigma (su desviacion tipica movil sobre w sesiones) y el retorno
    acumulado desde la entrada dentro de la sesion europea del mismo dia.

    Convencion: el indice temporal marca la APERTURA de cada barra horaria en
    UTC (barra que abre a las H, cierra a las H+1). Con esto:
      - "barra que abre a las 08:00 UTC"  -> index.hour == 8
      - "barra que cierra a las 16:00 UTC" -> index.hour == 15 (abre a las 15)
      - sesion nocturna (cierre entre 22:00 del dia previo y 06:00 del dia
        actual) -> ultima barra nocturna es la que cierra a las 06:00, es
        decir la que abre a las 05:00 -> index.hour == 5
    """
    close = df["close"]
    hour = df.index.hour

    night_end_mask = hour == 5     # ultima barra de la sesion nocturna (cierra 06:00)
    euro_close_mask = hour == 15   # ultima barra de la sesion europea (cierra 16:00)
    entry_bar_mask = hour == 8     # segunda barra de la sesion europea (abre 08:00)

    # Cierre europeo previo conocido en cada instante (solo hacia adelante).
    close_h15_ffill = close.where(euro_close_mask).ffill()

    # Retorno log de la sesion nocturna, evaluado unicamente en la barra en la
    # que esa sesion queda completamente cerrada (hour == 5). En ese instante
    # close_h15_ffill contiene todavia el cierre europeo del dia anterior,
    # porque el cierre europeo de "hoy" aun no ha ocurrido.
    n_raw_at_night_end = np.log(close / close_h15_ffill)
    n_point = n_raw_at_night_end.where(night_end_mask)

    # Serie compacta (una observacion por sesion nocturna cerrada), en orden
    # cronologico, para calcular la desviacion tipica movil sobre w sesiones.
    night_n_sparse = n_point.dropna()
    sigma_sparse = night_n_sparse.rolling(window=w, min_periods=w).std()

    # Se propagan hacia adelante (solo hacia el futuro respecto al momento en
    # que la informacion existio) para poder leerlos en cualquier barra
    # posterior sin usar datos que aun no se conocian.
    n_full = night_n_sparse.reindex(df.index).ffill()
    sigma_full = sigma_sparse.reindex(df.index).ffill()

    # Marca si hubo entrada valida ese dia, y el precio de referencia (cierre
    # de la barra de entrada), propagados hacia adelante dentro del mismo dia.
    valid_signal = n_full.notna() & sigma_full.notna() & (sigma_full > 0)
    entry_condition = entry_bar_mask & valid_signal & (n_full < -z * sigma_full)

    entry_marker_point = pd.Series(
        np.where(entry_bar_mask, entry_condition.astype(float), np.nan),
        index=df.index,
    )
    entered_today = entry_marker_point.ffill().fillna(0.0) > 0.5

    entry_price_point = close.where(entry_bar_mask)
    entry_price_full = entry_price_point.ffill()

    day_key = df.index.floor("D")
    entry_day_point = pd.Series(day_key, index=df.index).where(entry_bar_mask)
    entry_day_full = entry_day_point.ffill()
    same_day_as_entry = day_key == entry_day_full

    # Retorno acumulado desde la barra de entrada, solo tiene sentido cuando
    # hubo entrada ese mismo dia; en el resto de casos se deja como NaN.
    running_return = np.log(close / entry_price_full)
    running_return = running_return.where(entered_today & same_day_as_entry)

    return {
        "hour": hour,
        "euro_close_mask": euro_close_mask,
        "entry_bar_mask": entry_bar_mask,
        "n_full": n_full,
        "sigma_full": sigma_full,
        "entry_condition": entry_condition,
        "entered_today": entered_today,
        "same_day_as_entry": same_day_as_entry,
        "running_return": running_return,
    }


def indicators(df, w, z, m, s):
    core = _night_reversion_core(df, w, z, m, s)
    out = pd.DataFrame(index=df.index)
    out["night_return"] = core["n_full"]
    out["night_sigma"] = core["sigma_full"]
    out["running_return"] = core["running_return"]
    out["entry_threshold"] = -z * core["sigma_full"]
    out["tp_threshold"] = m * core["sigma_full"]
    out["stop_threshold"] = -s * core["sigma_full"]
    return out


def generate_signals(df, w, z, m, s):
    core = _night_reversion_core(df, w, z, m, s)

    hour = core["hour"]
    running_return = core["running_return"]
    entered_today = core["entered_today"]
    same_day_as_entry = core["same_day_as_entry"]
    sigma_full = core["sigma_full"]

    entries = core["entry_condition"].fillna(False)

    # Ventana intradia posterior a la barra de entrada y anterior al cierre
    # forzado de la sesion europea (horas 09:00 a 14:00 UTC).
    intraday_window = (hour >= 9) & (hour <= 14)

    early_tp = running_return > (m * sigma_full)
    early_stop = running_return < (-s * sigma_full)

    exit_early = (
        intraday_window
        & entered_today
        & same_day_as_entry
        & (early_tp.fillna(False) | early_stop.fillna(False))
    )

    exit_forced = core["euro_close_mask"] & entered_today & same_day_as_entry

    exits = (exit_forced | exit_early).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits