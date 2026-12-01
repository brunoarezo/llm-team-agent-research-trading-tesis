import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "frac_concesion": (0.15, 0.55, "float"),
    "k_objetivo": (0.80, 1.40, "float"),
    "hold_max": (2, 8, "int"),
}


def _bloque_info(df):
    """Calcula, para cada fila cuya hora sea 16, los valores agregados del
    bloque de contado (horas 10,12,14,16 del mismo día del broker).
    Devuelve DataFrames/Series alineados con df, con NaN fuera de las barras
    de hora 16 o cuando el bloque no es válido (integridad/festivos)."""
    idx = df.index
    hours = idx.hour
    day = idx.normalize()

    o = df["open"].values
    h = df["high"].values
    l = df["low"].values
    c = df["close"].values
    v = df["volume"].values

    n = len(df)
    o10 = np.full(n, np.nan)
    L = np.full(n, np.nan)
    H = np.full(n, np.nan)
    i_min = np.full(n, -1)
    i_max = np.full(n, -1)
    valido = np.zeros(n, dtype=bool)

    # Agrupar por día usando posiciones, recorriendo una sola vez (sin mirar futuro
    # respecto a la propia barra 16, ya que el bloque completo solo se conoce y usa
    # en el instante del cierre de la barra de hora 16, que es la última del bloque).
    day_codes = pd.factorize(day)[0]
    start = 0
    for d in np.unique(day_codes):
        mask = day_codes == d
        pos = np.where(mask)[0]
        hrs = hours[pos]
        # localizar posiciones de horas 10,12,14,16 dentro de este día
        sel = {}
        for target in (10, 12, 14, 16):
            w = pos[hrs == target]
            if len(w) == 1:
                sel[target] = w[0]
        if len(sel) == 4:
            p10, p12, p14, p16 = sel[10], sel[12], sel[14], sel[16]
            block_pos = [p10, p12, p14, p16]
            rng_ok = all((h[p] - l[p]) > 0 for p in block_pos)
            vol_ok = all(v[p] > 0 for p in block_pos)
            if rng_ok and vol_ok:
                lows = np.array([l[p10], l[p12], l[p14], l[p16]])
                highs = np.array([h[p10], h[p12], h[p14], h[p16]])
                imn = int(np.argmin(lows))
                imx = int(np.argmax(highs))
                Lval = lows[imn]
                Hval = highs[imx]
                p = p16
                o10[p] = o[p10]
                L[p] = Lval
                H[p] = Hval
                i_min[p] = imn
                i_max[p] = imx
                valido[p] = True

    rango = H - L
    out = pd.DataFrame({
        "o10": o10,
        "L": L,
        "H": H,
        "rango": rango,
        "i_min": i_min,
        "i_max": i_max,
        "valido": valido,
        "c16": c,
    }, index=idx)
    return out


def indicators(df, frac_concesion, k_objetivo, hold_max):
    info = _bloque_info(df)

    frac = np.where(info["valido"] & (info["rango"] > 0),
                     (info["o10"] - info["L"]) / info["rango"], np.nan)
    pos_cierre = np.where(info["valido"] & (info["rango"] > 0),
                           (info["c16"] - info["L"]) / info["rango"], np.nan)

    es_candidata = (
        info["valido"]
        & (info["i_min"] < info["i_max"])
        & (pos_cierre >= 0.5)
        & (frac >= frac_concesion)
    )

    out = pd.DataFrame({
        "o10": info["o10"],
        "L": info["L"],
        "H": info["H"],
        "rango": info["rango"],
        "frac_concesion_obs": frac,
        "pos_cierre_frac": pos_cierre,
        "i_min": info["i_min"],
        "i_max": info["i_max"],
        "es_candidata": es_candidata.astype(float),
        "objetivo_nivel": info["L"] + k_objetivo * info["rango"],
    }, index=df.index)
    return out


def generate_signals(df, frac_concesion, k_objetivo, hold_max):
    ind = indicators(df, frac_concesion, k_objetivo, hold_max)
    hours = df.index.hour

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close = df["close"].values
    es_candidata = ind["es_candidata"].values.astype(bool)
    L = ind["L"].values
    rango = ind["rango"].values
    is_session_bar = np.isin(hours, [10, 12, 14, 16])

    # Posiciones de barras de sesión en orden temporal (hours 10,12,14,16)
    session_positions = np.where(is_session_bar)[0]

    in_position = False
    entry_session_idx = None  # índice dentro de session_positions
    target_level = None

    # mapa posición -> índice dentro de session_positions
    pos_to_sidx = {p: i for i, p in enumerate(session_positions)}

    for i in range(n):
        if not is_session_bar[i]:
            continue
        sidx = pos_to_sidx[i]

        if in_position:
            bars_held = sidx - entry_session_idx
            reached_target = close[i] >= target_level
            if reached_target or bars_held >= hold_max:
                exits[i] = True
                in_position = False
                entry_session_idx = None
                target_level = None
            continue

        # Solo se puede entrar al cierre de la barra de hora 16
        if hours[i] == 16 and es_candidata[i]:
            entries[i] = True
            in_position = True
            entry_session_idx = sidx
            target_level = L[i] + k_objetivo * rango[i]

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s