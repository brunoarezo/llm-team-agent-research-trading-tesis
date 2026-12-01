import pandas as pd
import numpy as np

PARAM_SPACE = {
    "cut_hour": (18, 23, "int"),     # hora GMT en la que cae el corte diario del CFD
    "k": (1.0, 4.0, "float"),        # umbral de retorno anómalo, en desviaciones típicas
    "vol_win": (10, 60, "int"),      # ventana (en barras de 15min) para estimar volatilidad/rango normal
    "r_mult": (1.0, 4.0, "float"),   # umbral de rango anómalo, en múltiplos del rango medio
    "hold": (2, 10, "int"),          # barras máximas en la posición tras la reapertura
}


def indicators(df, cut_hour, k, vol_win, r_mult, hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Retorno de cada barra (usa solo el cierre actual y el anterior).
    ret = close.pct_change()

    # Volatilidad "normal" de las últimas vol_win barras, retrasada una barra
    # para no incluir en el propio umbral la barra que se está evaluando.
    vol = ret.rolling(vol_win, min_periods=vol_win).std()
    vol_lagged = vol.shift(1)

    # Rango de cada barra y rango medio "normal", igualmente retrasado.
    rng = high - low
    avg_rng = rng.rolling(vol_win, min_periods=vol_win).mean()
    avg_rng_lagged = avg_rng.shift(1)

    # Barra que engloba el corte diario: la primera barra de 15min de esa hora GMT.
    is_cutoff_bar = (df.index.hour == cut_hour) & (df.index.minute == 0)
    is_cutoff_bar = pd.Series(is_cutoff_bar, index=df.index).astype(float)

    # Punto medio de la barra (referencia de recuperación para la salida anticipada).
    mid = (high + low) / 2.0

    # Puntuaciones continuas de la dislocación.
    dislocation_score = ret / vol_lagged.replace(0.0, np.nan)
    range_ratio = rng / avg_rng_lagged.replace(0.0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["vol_lagged"] = vol_lagged
    out["rng"] = rng
    out["avg_rng_lagged"] = avg_rng_lagged
    out["is_cutoff_bar"] = is_cutoff_bar
    out["mid"] = mid
    out["dislocation_score"] = dislocation_score
    out["range_ratio"] = range_ratio
    return out


def generate_signals(df, cut_hour, k, vol_win, r_mult, hold):
    ind = indicators(df, cut_hour, k, vol_win, r_mult, hold)

    ret = ind["ret"]
    vol_lagged = ind["vol_lagged"]
    rng = ind["rng"]
    avg_rng_lagged = ind["avg_rng_lagged"]
    is_cutoff_bar = ind["is_cutoff_bar"] > 0.5
    mid = ind["mid"]

    # Dislocación: barra del corte con caída anómala y rango anómalo.
    dislocation = (
        is_cutoff_bar
        & (ret < -k * vol_lagged)
        & (rng > r_mult * avg_rng_lagged)
    )

    n = len(df)
    close_vals = df["close"].to_numpy()
    mid_vals = mid.to_numpy()
    dislocation_vals = dislocation.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    dislocation_positions = np.nonzero(dislocation_vals)[0]

    for pos in dislocation_positions:
        entry_pos = pos + 1
        if entry_pos >= n:
            continue  # la dislocación fue la última barra disponible, no hay reapertura

        entries_arr[entry_pos] = True
        ref_mid = mid_vals[pos]

        max_hold_pos = min(entry_pos + hold, n - 1)

        exit_pos = None
        # Salida anticipada: el precio recupera el punto medio de la barra de dislocación.
        for j in range(entry_pos, max_hold_pos + 1):
            if close_vals[j] >= ref_mid:
                exit_pos = j
                break

        if exit_pos is None:
            exit_pos = max_hold_pos

        exits_arr[exit_pos] = True

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits