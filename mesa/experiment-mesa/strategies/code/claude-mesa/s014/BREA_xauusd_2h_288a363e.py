import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Oro 2h: conquista del maximo ordinal de mechas
#
# Entrada: largo cuando close[t] supera el p_hi-esimo valor mas alto (por
#          CONTEO FIJO, no por cuantil) de los "high" de las n barras
#          operables inmediatamente anteriores a t. Las barras de la hora
#          00:00 del broker se excluyen de la construccion de las ventanas
#          y, si la señal cae en una de ellas, se descarta (se reevalua en
#          la barra siguiente de forma natural).
#
# Salida:  se cierra cuando close[t] cae por debajo del p_out-esimo valor
#          mas bajo de los "low" de las m=round(n/3) barras operables
#          inmediatamente anteriores a t, o al cumplirse un presupuesto de
#          ciclo de 5*n barras en posicion. Si la señal de salida cae en una
#          barra de las 00:00 la salida se ejecuta al cierre de la barra
#          siguiente (deferida, no descartada).
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "n": (30, 150, "int"),
    "p_hi": (2, 15, "int"),
    "p_out": (2, 10, "int"),
}


def _rolling_order_stat(values: pd.Series, window: int, ascending: bool) -> np.ndarray:
    """Rolling (inclusive) order statistic over `values`, window `window`.

    ascending=True  -> devuelve, para cada posicion, el valor en el indice
                        `rank` fijo tras ordenar ascendente (usado para lows).
    ascending=False -> idem pero el rank se interpreta sobre el orden
                        descendente (usado para highs).

    Esta funcion solo calcula el estadistico "inclusivo" (ventana que
    termina en la propia fila); el desplazamiento para excluir la barra
    actual se aplica fuera, al mapear de vuelta al indice completo.
    """
    arr = values.to_numpy(dtype=float)
    out = np.full(arr.shape[0], np.nan)
    if window <= 0 or window > arr.shape[0]:
        return out
    # ventana deslizante via strides para evitar un loop puro en Python
    for i in range(window - 1, arr.shape[0]):
        window_vals = arr[i - window + 1 : i + 1]
        out[i] = window_vals  # placeholder, reemplazado abajo
    return out


def _order_stat_lookup(compact_values: pd.Series, window: int, rank: int, highest: bool) -> np.ndarray:
    """Para la serie compacta (solo barras operables), calcula el rank-esimo
    valor (mas alto si highest=True, mas bajo si highest=False) de cada
    ventana inclusiva de tamaño `window`, y devuelve un array de longitud
    len(compact_values)+1 tal que `lookup[k]` es el estadistico calculado
    sobre las ultimas `window` filas compactas ESTRICTAMENTE ANTERIORES a la
    fila compacta k (k = cantidad de barras operables previas). lookup[0] es
    NaN (no hay historia) y lookup[k] es NaN si k < window.
    """
    arr = compact_values.to_numpy(dtype=float)
    n_compact = arr.shape[0]
    raw = np.full(n_compact, np.nan)
    if window >= 1:
        for i in range(window - 1, n_compact):
            w = arr[i - window + 1 : i + 1]
            s = np.sort(w)
            if highest:
                raw[i] = s[window - rank]  # rank-esimo mas alto
            else:
                raw[i] = s[rank - 1]  # rank-esimo mas bajo
    lookup = np.concatenate(([np.nan], raw))
    return lookup


def _compute_levels(df: pd.DataFrame, n: int, p_hi: int, p_out: int):
    m = max(1, int(round(n / 3)))
    p_hi_eff = max(2, min(int(p_hi), n - 1))
    p_out_eff = max(1, min(int(p_out), m - 1)) if m > 1 else 1

    hour = df.index.hour
    operable = pd.Series(hour != 0, index=df.index)

    cnt_before = operable.cumsum().shift(1).fillna(0).astype(int).to_numpy()

    compact_high = df.loc[operable, "high"]
    compact_low = df.loc[operable, "low"]
    n_compact = compact_high.shape[0]

    h_lookup = _order_stat_lookup(compact_high, n, p_hi_eff, highest=True)
    l_lookup = _order_stat_lookup(compact_low, m, p_out_eff, highest=False)

    cnt_before_h = np.clip(cnt_before, 0, n_compact)
    H = h_lookup[cnt_before_h]
    L = l_lookup[cnt_before_h]

    H = pd.Series(H, index=df.index)
    L = pd.Series(L, index=df.index)
    return H, L, m, p_hi_eff, p_out_eff, operable


def indicators(df, n, p_hi, p_out):
    H, L, m, p_hi_eff, p_out_eff, operable = _compute_levels(df, n, p_hi, p_out)
    out = pd.DataFrame(index=df.index)
    out["H_nivel_entrada"] = H
    out["L_nivel_salida"] = L
    out["m_ventana_salida"] = float(m)
    out["es_00_broker"] = (~operable).astype(float)
    return out


def generate_signals(df, n, p_hi, p_out):
    H, L, m, p_hi_eff, p_out_eff, operable = _compute_levels(df, n, p_hi, p_out)

    close = df["close"].to_numpy(dtype=float)
    is_00 = (~operable).to_numpy()
    H_vals = H.to_numpy(dtype=float)
    L_vals = L.to_numpy(dtype=float)

    raw_entry = close > H_vals
    raw_exit = close < L_vals

    n_bars = len(df)
    entries = np.zeros(n_bars, dtype=bool)
    exits = np.zeros(n_bars, dtype=bool)

    cycle_budget = 5 * n

    in_position = False
    entry_i = -1
    pending_exit_deferred = False

    for i in range(n_bars):
        if pending_exit_deferred:
            exits[i] = True
            in_position = False
            entry_i = -1
            pending_exit_deferred = False
            continue

        if not in_position:
            if (not is_00[i]) and raw_entry[i] and not np.isnan(H_vals[i]):
                entries[i] = True
                in_position = True
                entry_i = i
            continue
        else:
            bars_held = i - entry_i
            if bars_held >= cycle_budget:
                exits[i] = True
                in_position = False
                entry_i = -1
                continue

            if raw_exit[i] and not np.isnan(L_vals[i]):
                if is_00[i]:
                    pending_exit_deferred = True
                else:
                    exits[i] = True
                    in_position = False
                    entry_i = -1
            continue

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s