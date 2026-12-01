import pandas as pd
import numpy as np

# Ventana horaria de la sesion americana (UTC). Se fija como constante
# estructural del patron (no como parametro libre) porque define QUE
# sesion se mide, no la sensibilidad de la senal.
HORA_INI = 13
HORA_FIN = 19
HORA_ENTRADA = HORA_FIN + 1  # primera barra posterior al cierre de la ventana

PARAM_SPACE = {
    "umbral_caida": (0.001, 0.02, "float"),
    "rango_min": (0.5, 2.5, "float"),
    "hold_bars": (1, 10, "int"),
    "stop_frac": (0.002, 0.02, "float"),
    "n_sesiones": (10, 40, "int"),
}


def _session_stats(df, n_sesiones):
    """Calcula, por fecha, las estadisticas de la ventana americana y las
    proyecta sobre las barras del propio df solo a partir de la primera
    barra posterior al cierre de la ventana (causal, sin fuga)."""
    hour = df.index.hour
    fecha = pd.Series(df.index.normalize(), index=df.index)

    mask_ventana = (hour >= HORA_INI) & (hour <= HORA_FIN)

    idx_vacio = pd.Index([], name="fecha")
    session = pd.DataFrame(
        {
            "apertura_primera": pd.Series(dtype=float),
            "cierre_ultima": pd.Series(dtype=float),
            "high_max": pd.Series(dtype=float),
            "low_min": pd.Series(dtype=float),
        },
        index=idx_vacio,
    )

    if mask_ventana.any():
        sub = df.loc[mask_ventana]
        grp = fecha.loc[mask_ventana]
        session = sub.groupby(grp).agg(
            apertura_primera=("open", "first"),
            cierre_ultima=("close", "last"),
            high_max=("high", "max"),
            low_min=("low", "min"),
        )

    session["ret_sesion"] = session["cierre_ultima"] / session["apertura_primera"] - 1.0
    session["rango_total"] = session["high_max"] - session["low_min"]
    # media del rango de ventana de las ultimas n_sesiones sesiones PREVIAS
    # (shift(1) excluye la sesion actual, evitando usar su propio dato)
    session["rango_medio"] = (
        session["rango_total"].shift(1).rolling(n_sesiones, min_periods=n_sesiones).mean()
    )

    ret_full = fecha.map(session["ret_sesion"])
    rango_full = fecha.map(session["rango_total"])
    rango_medio_full = fecha.map(session["rango_medio"])

    # Solo es informacion disponible en las barras posteriores al cierre
    # de la ventana del mismo dia (toda la ventana ya cerro).
    valido = hour > HORA_FIN

    ret_sesion = ret_full.where(valido)
    rango_total = rango_full.where(valido)
    rango_medio = rango_medio_full.where(valido)

    return ret_sesion, rango_total, rango_medio


def indicators(df, umbral_caida, rango_min, hold_bars, stop_frac, n_sesiones):
    ret_sesion, rango_total, rango_medio = _session_stats(df, n_sesiones)

    out = pd.DataFrame(index=df.index)
    out["ret_sesion"] = ret_sesion
    out["rango_total"] = rango_total
    out["rango_medio"] = rango_medio
    out["rango_umbral"] = rango_min * rango_medio
    out["caida_umbral"] = -umbral_caida
    return out


def generate_signals(df, umbral_caida, rango_min, hold_bars, stop_frac, n_sesiones):
    ind = indicators(df, umbral_caida, rango_min, hold_bars, stop_frac, n_sesiones)

    hour = df.index.hour
    hora_entrada_mask = pd.Series(hour == HORA_ENTRADA, index=df.index)

    cond_caida = ind["ret_sesion"] < -umbral_caida
    cond_rango = ind["rango_total"] > (rango_min * ind["rango_medio"])
    datos_validos = ind["ret_sesion"].notna() & ind["rango_medio"].notna()

    entries = (hora_entrada_mask & cond_caida & cond_rango & datos_validos).fillna(False)
    entries = entries.astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    open_arr = df["open"].to_numpy()
    low_arr = df["low"].to_numpy()

    entry_positions = np.flatnonzero(entries.to_numpy())

    for pos in entry_positions:
        entry_price = open_arr[pos]
        stop_price = entry_price * (1.0 - stop_frac)
        limite_pos = min(pos + hold_bars, n - 1)

        exit_pos = limite_pos
        for j in range(pos + 1, limite_pos + 1):
            if low_arr[j] < stop_price:
                exit_pos = j
                break

        exits.iloc[exit_pos] = True

    return entries, exits