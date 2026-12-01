import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# PARAM_SPACE
# ---------------------------------------------------------------------------
PARAM_SPACE = {
    "dose": (0.2, 2.0, "float"),
    "exit_hour": (1, 8, "int"),
    "sl_frac": (0.5, 4.0, "float"),
}

SIGMA_WIN = 60  # constante: jornadas de broker validas usadas para la sigma


# ---------------------------------------------------------------------------
# Helpers internos
# ---------------------------------------------------------------------------
def _day_structures(df):
    """Construye, a partir de las barras horarias, la tabla por jornada de
    broker (apertura de hora 1, cierre de hora 21) y el mapa hora->posicion
    de cada jornada. No usa informacion futura: cada jornada solo se arma
    con sus propias barras."""
    hours = df.index.hour.to_numpy()
    opens = df["open"].to_numpy(dtype=float)
    closes = df["close"].to_numpy(dtype=float)
    dates = df.index.normalize()

    day_hour_pos = {}
    order = []
    seen = set()
    for pos in range(len(df)):
        d = dates[pos]
        if d not in seen:
            seen.add(d)
            order.append(d)
            day_hour_pos[d] = {}
        h = int(hours[pos])
        if h not in day_hour_pos[d]:
            day_hour_pos[d][h] = pos

    day_order = order  # ya viene en orden cronologico (df esta ordenado)
    day_index_map = {d: i for i, d in enumerate(day_order)}

    R_arr = np.full(len(day_order), np.nan)
    for i, d in enumerate(day_order):
        hm = day_hour_pos[d]
        if 1 in hm and 21 in hm:
            o = opens[hm[1]]
            c = closes[hm[21]]
            if o != 0 and not np.isnan(o) and not np.isnan(c):
                R_arr[i] = c / o - 1.0

    valid_mask = ~np.isnan(R_arr)
    sigma_full = np.full(len(day_order), np.nan)
    if valid_mask.any():
        sigma_valid = (
            pd.Series(R_arr[valid_mask])
            .rolling(window=SIGMA_WIN, min_periods=SIGMA_WIN)
            .std()
        )
        sigma_full[valid_mask] = sigma_valid.to_numpy()

    return {
        "hours": hours,
        "closes": closes,
        "dates": dates,
        "day_hour_pos": day_hour_pos,
        "day_order": day_order,
        "day_index_map": day_index_map,
        "R_arr": R_arr,
        "sigma_full": sigma_full,
    }


def _run(df, dose, exit_hour, sl_frac):
    n = len(df)
    st = _day_structures(df)
    hours = st["hours"]
    closes = st["closes"]
    dates = st["dates"]
    day_hour_pos = st["day_hour_pos"]
    day_order = st["day_order"]
    day_index_map = st["day_index_map"]
    R_arr = st["R_arr"]
    sigma_full = st["sigma_full"]
    n_days = len(day_order)

    R_bar = np.full(n, np.nan)
    sigma_bar = np.full(n, np.nan)
    d_bar = np.full(n, np.nan)
    stop_bar = np.full(n, np.nan)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    def first_day_with_hours_1_22(start_dj):
        """Busca hacia adelante la primera jornada con barras de hora 1..22
        y devuelve (indice_de_jornada, hora_elegida, posicion)."""
        dj = start_dj
        while dj < n_days:
            hm = day_hour_pos[day_order[dj]]
            candidates = sorted(h for h in hm.keys() if 1 <= h <= 22)
            if candidates:
                return dj, candidates[0], hm[candidates[0]]
            dj += 1
        return None, None, None

    di = 0
    while di < n_days:
        d = day_order[di]
        hm = day_hour_pos[d]
        if 21 not in hm:
            di += 1
            continue

        pos21 = hm[21]
        day_i = day_index_map[d]
        Rt = R_arr[day_i]
        sigma_t = sigma_full[day_i]

        if np.isnan(Rt) or np.isnan(sigma_t):
            di += 1
            continue

        dt_mag = -Rt
        R_bar[pos21] = Rt
        sigma_bar[pos21] = sigma_t
        d_bar[pos21] = dt_mag

        if not (Rt <= -dose * sigma_t):
            di += 1
            continue

        # --- ENTRADA ---
        entries[pos21] = True
        entry_price = closes[pos21]
        stop_level = entry_price * (1.0 - sl_frac * dt_mag)

        # jornada siguiente con barras
        dj = di + 1
        next_day_idx = None
        while dj < n_days:
            if len(day_hour_pos[day_order[dj]]) > 0:
                next_day_idx = dj
                break
            dj += 1

        target_idx = None
        if next_day_idx is not None:
            hm2 = day_hour_pos[day_order[next_day_idx]]
            if exit_hour in hm2:
                target_idx = hm2[exit_hour]
            else:
                dk, _, pos_k = first_day_with_hours_1_22(next_day_idx)
                target_idx = pos_k

        if target_idx is None:
            remaining = [p for p in range(pos21 + 1, n) if 1 <= hours[p] <= 22]
            target_idx = remaining[-1] if remaining else None

        if target_idx is None:
            # no hay mas datos para cerrar la posicion: se detiene la simulacion
            break

        exit_idx = None
        for p in range(pos21 + 1, target_idx + 1):
            if 1 <= hours[p] <= 22 and closes[p] <= stop_level:
                exit_idx = p
                break
        if exit_idx is None:
            exit_idx = target_idx

        exits[exit_idx] = True
        stop_bar[pos21 : exit_idx + 1] = stop_level

        exit_date = dates[exit_idx]
        exit_day_idx = day_index_map[exit_date]
        di = exit_day_idx if exit_day_idx > di else di + 1

    return {
        "R": R_bar,
        "sigma": sigma_bar,
        "d": d_bar,
        "stop": stop_bar,
        "entries": entries,
        "exits": exits,
    }


# ---------------------------------------------------------------------------
# Contrato
# ---------------------------------------------------------------------------
def indicators(df, dose, exit_hour, sl_frac):
    out = _run(df, dose, exit_hour, sl_frac)
    return pd.DataFrame(
        {
            "R": out["R"],
            "sigma": out["sigma"],
            "d": out["d"],
            "stop_level": out["stop"],
        },
        index=df.index,
    )


def generate_signals(df, dose, exit_hour, sl_frac):
    out = _run(df, dose, exit_hour, sl_frac)
    entries = pd.Series(out["entries"], index=df.index)
    exits = pd.Series(out["exits"], index=df.index)
    return entries, exits