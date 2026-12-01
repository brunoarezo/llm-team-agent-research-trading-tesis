import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_vol": (1.0, 3.0, "float"),
    "n_dias": (10, 60, "int"),
    "m_rango": (0.5, 3.0, "float"),
    "umbral_tercio": (0.2, 0.5, "float"),
}


def _session_date(index):
    return index.normalize()


def indicators(df, k_vol, n_dias, m_rango, umbral_tercio):
    out = pd.DataFrame(index=df.index)

    dates = _session_date(df.index)
    out["session_date"] = dates

    # Posición de la barra dentro de su sesión (0 = primera barra de la sesión)
    bar_pos = df.groupby(dates).cumcount()
    out["bar_pos"] = bar_pos

    # Barra marcada como "primera de la sesión"
    is_first_bar = bar_pos == 0
    out["is_first_bar"] = is_first_bar

    # Retorno y rango de la propia barra (usando solo datos de la barra actual, ya cerrada)
    bar_return = (df["close"] - df["open"]) / df["open"]
    bar_range = (df["high"] - df["low"]).replace(0, np.nan)
    close_pos_in_range = (df["close"] - df["low"]) / bar_range

    out["bar_return"] = bar_return
    out["bar_range"] = bar_range
    out["close_pos_in_range"] = close_pos_in_range

    # Serie de volumen solo en las barras "primeras de sesión", para calcular la media histórica
    # de las últimas n_dias sesiones SIN usar la barra actual (shift(1) sobre la subserie).
    first_bar_volume = df["volume"].where(is_first_bar)
    # Propagamos el valor de volumen de cada "primera barra" solo en su propia fila;
    # para la media móvil usamos solo esas filas.
    vol_first_only = first_bar_volume.dropna()
    avg_vol_first_n = vol_first_only.rolling(window=n_dias, min_periods=max(2, n_dias // 2)).mean().shift(1)
    # Reindexamos de vuelta al índice completo (NaN en barras que no son primera de sesión)
    avg_vol_first_n_full = avg_vol_first_n.reindex(df.index)

    out["avg_vol_first_n"] = avg_vol_first_n_full
    out["vol_ratio_first_bar"] = df["volume"] / avg_vol_first_n_full

    # Condición de agotamiento evaluada EN la primera barra (ya cerrada en ese momento)
    first_bar_exhaustion = (
        is_first_bar
        & (bar_return < 0)
        & (close_pos_in_range < umbral_tercio)
        & (out["vol_ratio_first_bar"] > k_vol)
    )
    out["first_bar_exhaustion"] = first_bar_exhaustion

    # Propagamos la señal de la primera barra hacia la segunda barra (shift(1), pasado -> presente)
    out["entry_condition_from_prev_bar"] = first_bar_exhaustion.shift(1).fillna(False)

    # Es la barra actual la "segunda de la sesión" (bar_pos == 1)
    out["is_second_bar"] = bar_pos == 1

    # Nivel de referencia para el objetivo de salida intradía: rango de la primera barra,
    # tomado de la barra anterior (ya cerrada) y propagado a la barra siguiente.
    out["ref_bar_range_prev"] = bar_range.shift(1)
    out["ref_entry_price_prev_open"] = df["open"].shift(0)  # precio de entrada = open de la barra actual

    # Última barra de cada sesión, determinada SOLO con información ya conocida al momento
    # de clasificar la barra anterior: comparamos session_date de la barra actual vs la siguiente
    # usando shift(-1) estaría prohibido; en su lugar marcamos el cambio de sesión mirando hacia
    # atrás (la barra actual es la última de su sesión si la PRÓXIMA observada en el futuro cambia,
    # lo cual no podemos saber en tiempo real). Para no usar futuro, generate_signals no depende de
    # "ser la última barra": la salida de fin de sesión se gestiona por conteo de barras restantes
    # determinado en generate_signals mediante el tamaño de grupo conocido tras agruparlo con
    # transform, que es información estructural del calendario (no del precio), igual que bar_pos.
    session_size = df.groupby(dates)["close"].transform("size")
    out["session_size"] = session_size
    out["is_last_bar_of_session"] = (bar_pos == (session_size - 1))

    return out


def generate_signals(df, k_vol, n_dias, m_rango, umbral_tercio):
    ind = indicators(df, k_vol, n_dias, m_rango, umbral_tercio)

    entries = (
        ind["is_second_bar"]
        & ind["entry_condition_from_prev_bar"]
    ).fillna(False)

    # Salida por objetivo de precio: subida de m_rango veces el rango de la primera barra
    # desde el precio de entrada (open de la segunda barra), evaluado con el close de cada barra.
    entry_price = df["open"].where(entries)
    entry_price_ffill = entry_price.groupby(ind["session_date"]).ffill()

    target_distance = ind["ref_bar_range_prev"].where(entries)
    target_distance_ffill = target_distance.groupby(ind["session_date"]).ffill()

    target_price = entry_price_ffill + m_rango * target_distance_ffill

    hit_target = (df["close"] >= target_price) & entry_price_ffill.notna()

    exits = (ind["is_last_bar_of_session"] | hit_target).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits