import pandas as pd
import numpy as np

# Convencion de pares: df_a = gdaxi (europeo), df_b = sp500 (americano).
# "Largo el spread" = comprar gdaxi (df_a) y vender sp500 (df_b).

PARAM_SPACE = {
    "n_vol": (10, 60, "int"),
    "umbral_exceso": (0.3, 3.0, "float"),
    "n_hold": (1, 5, "int"),
    "hold_max": (2, 10, "int"),
}


def _build_day_state(df_a, df_b, n_vol):
    """
    Para cada dia habil r en el que gdaxi cotiza, ancla en la PRIMERA barra
    de 4h de esa sesion (la barra de reaccion) los siguientes valores,
    todos calculables con informacion ya cerrada en ese instante:

      - reaccion_raw: retorno de gdaxi en esa primera barra (frente a su
        cierre previo, que es el cierre europeo del dia habil anterior).
      - arrastre_raw_prev: retorno de sp500 desde el precio que tenia en el
        momento del cierre europeo HASTA su propio cierre americano, del
        dia habil ANTERIOR (el tramo que gdaxi no pudo cotizar).
      - vol_prev: desviacion tipica movil causal de arrastre_raw sobre los
        ultimos n_vol dias, evaluada al cierre del dia habil anterior.

    El arrastre y el cierre americano del dia habil anterior ya son datos
    pasados en el momento en que gdaxi reabre, asi que no hay fuga temporal.
    """
    n = len(df_a)
    close_a = df_a["close"].to_numpy(dtype=float)
    idx_a = df_a.index
    day_a = idx_a.normalize()

    close_b = df_b["close"].to_numpy(dtype=float)
    idx_b = df_b.index
    day_b = idx_b.normalize()

    first_pos = {}
    last_pos = {}
    days_order = []
    for i in range(n):
        d = day_a[i]
        if d not in first_pos:
            first_pos[d] = i
            days_order.append(d)
        last_pos[d] = i

    sp_last_pos = {}
    for j in range(len(df_b)):
        sp_last_pos[day_b[j]] = j

    n_days = len(days_order)

    # arrastre_raw(d): retorno de sp500 desde su precio "al cierre europeo"
    # (ultimo precio conocido de sp500 en o antes de ese instante) hasta el
    # cierre americano del mismo dia habil d.
    arrastre_raw = np.full(n_days, np.nan)
    for k, d in enumerate(days_order):
        ts_close_eu = idx_a[last_pos[d]]
        pos_b = idx_b.searchsorted(ts_close_eu, side="right") - 1
        if pos_b < 0:
            continue
        j_end = sp_last_pos.get(d)
        if j_end is None:
            continue
        sp_start = close_b[pos_b]
        sp_end = close_b[j_end]
        if sp_start == 0 or np.isnan(sp_start) or np.isnan(sp_end):
            continue
        arrastre_raw[k] = sp_end / sp_start - 1.0

    # volatilidad causal (trailing) del arrastre
    vol = np.full(n_days, np.nan)
    for k in range(n_days):
        lo = max(0, k - n_vol + 1)
        window = arrastre_raw[lo:k + 1]
        window = window[~np.isnan(window)]
        if window.size >= 2:
            vol[k] = float(np.std(window, ddof=1))

    # reaccion_raw(dia r): retorno de gdaxi en su primera barra del dia r
    reaccion_raw = np.full(n_days, np.nan)
    for k, d in enumerate(days_order):
        pos = first_pos[d]
        if pos > 0:
            prev_close = close_a[pos - 1]
            if prev_close != 0 and not np.isnan(prev_close):
                reaccion_raw[k] = close_a[pos] / prev_close - 1.0

    # arrastre y vol del dia habil ANTERIOR, alineados con la barra de reaccion
    arrastre_raw_prev = np.full(n_days, np.nan)
    vol_prev = np.full(n_days, np.nan)
    if n_days > 1:
        arrastre_raw_prev[1:] = arrastre_raw[:-1]
        vol_prev[1:] = vol[:-1]

    exceso = np.full(n_days, np.nan)
    arrastre_t = np.full(n_days, np.nan)
    reaccion_t = np.full(n_days, np.nan)
    for k in range(n_days):
        v = vol_prev[k]
        a = arrastre_raw_prev[k]
        r = reaccion_raw[k]
        if (not np.isnan(v)) and v > 0 and (not np.isnan(a)) and (not np.isnan(r)):
            arrastre_t[k] = a / v
            reaccion_t[k] = r / v
            exceso[k] = reaccion_t[k] - arrastre_t[k]

    bar_pos = np.array([first_pos[d] for d in days_order], dtype=int)

    return {
        "n": n,
        "bar_pos": bar_pos,
        "close_a": close_a,
        "arrastre_raw_prev": arrastre_raw_prev,
        "vol_prev": vol_prev,
        "arrastre_t": arrastre_t,
        "reaccion_raw": reaccion_raw,
        "reaccion_t": reaccion_t,
        "exceso": exceso,
    }


def _full_series(df_a, state, key):
    out = np.full(state["n"], np.nan)
    out[state["bar_pos"]] = state[key]
    return pd.Series(out, index=df_a.index)


def indicators(df_a, df_b, n_vol, umbral_exceso, n_hold, hold_max):
    state = _build_day_state(df_a, df_b, n_vol)
    out = pd.DataFrame(index=df_a.index)
    out["arrastre_raw_prev"] = _full_series(df_a, state, "arrastre_raw_prev")
    out["vol_prev"] = _full_series(df_a, state, "vol_prev")
    out["arrastre_t"] = _full_series(df_a, state, "arrastre_t")
    out["reaccion_raw"] = _full_series(df_a, state, "reaccion_raw")
    out["reaccion_t"] = _full_series(df_a, state, "reaccion_t")
    out["exceso"] = _full_series(df_a, state, "exceso")
    return out


def generate_signals(df_a, df_b, n_vol, umbral_exceso, n_hold, hold_max):
    state = _build_day_state(df_a, df_b, n_vol)
    n = state["n"]
    close_a = state["close_a"]

    exceso_full = np.full(n, np.nan)
    arrastre_raw_full = np.full(n, np.nan)
    vol_full = np.full(n, np.nan)
    exceso_full[state["bar_pos"]] = state["exceso"]
    arrastre_raw_full[state["bar_pos"]] = state["arrastre_raw_prev"]
    vol_full[state["bar_pos"]] = state["vol_prev"]

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    posicion = 0  # 0 plano, 1 largo el spread (largo gdaxi), -1 corto el spread
    bars_held = 0
    entry_price_a = np.nan
    entry_arrastre_raw = np.nan
    entry_vol = np.nan

    for i in range(n):
        exited_this_bar = False

        if posicion != 0:
            bars_held += 1

            cum_ret = np.nan
            if not np.isnan(entry_price_a) and entry_price_a != 0:
                cum_ret = close_a[i] / entry_price_a - 1.0

            running_exceso = np.nan
            if (
                not np.isnan(cum_ret)
                and not np.isnan(entry_arrastre_raw)
                and not np.isnan(entry_vol)
                and entry_vol > 0
            ):
                running_exceso = (cum_ret - entry_arrastre_raw) / entry_vol

            crossed = False
            if posicion == 1 and not np.isnan(running_exceso) and running_exceso >= 0.0:
                crossed = True
            elif posicion == -1 and not np.isnan(running_exceso) and running_exceso <= 0.0:
                crossed = True

            if crossed or bars_held >= n_hold or bars_held >= hold_max:
                if posicion == 1:
                    salidas_largo[i] = True
                else:
                    salidas_corto[i] = True
                posicion = 0
                bars_held = 0
                exited_this_bar = True

        if posicion == 0 and not exited_this_bar:
            exc = exceso_full[i]
            if not np.isnan(exc):
                if exc < -umbral_exceso:
                    entradas_largo[i] = True
                    posicion = 1
                elif exc > umbral_exceso:
                    entradas_corto[i] = True
                    posicion = -1

                if posicion != 0:
                    bars_held = 0
                    entry_price_a = close_a[i]
                    entry_arrastre_raw = arrastre_raw_full[i]
                    entry_vol = vol_full[i]

    idx = df_a.index
    return (
        pd.Series(entradas_largo, index=idx),
        pd.Series(salidas_largo, index=idx),
        pd.Series(entradas_corto, index=idx),
        pd.Series(salidas_corto, index=idx),
    )