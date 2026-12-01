import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Bitcoin 4h: quiebre del techo que el reloj de volumen deja mas alto que el
# reloj de tiempo, el nivel que ningun flujo ha limpiado.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "vol_budget": (4, 20, "int"),
    "disc_min": (0.0, 0.02, "float"),
    "stop_atr": (0.5, 3.0, "float"),
}


def indicators(df, vol_budget, disc_min, stop_atr):
    vol_budget = int(vol_budget)

    close = df["close"]
    volume = df["volume"]
    high = df["high"]
    low = df["low"]
    n = len(df)

    # Mediana de volumen sobre una ventana constante de 500 barras previas
    # (causal: usa solo datos ya cerrados hasta t).
    vbase = volume.rolling(window=500, min_periods=500).median()

    vol_arr = volume.values.astype(float)
    close_arr = close.values.astype(float)
    vbase_arr = vbase.values

    cap = 6 * vol_budget  # tope de busqueda constante

    techo_vol_arr = np.full(n, np.nan)
    k_arr = np.full(n, np.nan)

    for t in range(n):
        vb = vbase_arr[t]
        if np.isnan(vb) or vb <= 0:
            continue
        target_vol = vol_budget * vb
        max_k = min(cap, t)  # no se puede ir antes del inicio de la serie
        if max_k <= 0:
            continue
        cum = 0.0
        found_k = None
        # cuenta hacia atras desde t-1 (k=1) hasta agotar el tope de busqueda
        for k in range(1, max_k + 1):
            cum += vol_arr[t - k]
            if cum >= target_vol:
                found_k = k
                break
        if found_k is None:
            continue
        k_arr[t] = found_k
        techo_vol_arr[t] = np.max(close_arr[t - found_k:t])

    techo_vol = pd.Series(techo_vol_arr, index=df.index)
    K = pd.Series(k_arr, index=df.index)

    # techo del reloj de tiempo: maximo de cierres de las vol_budget barras
    # previas a t (ventana nominal), estrictamente pasado (shift(1)).
    techo_tiempo = close.shift(1).rolling(
        window=vol_budget, min_periods=vol_budget
    ).max()

    # ATR(12) causal, ventana constante de 12 barras.
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=12, min_periods=12).mean()

    out = pd.DataFrame(
        {
            "vbase": vbase,
            "techo_vol": techo_vol,
            "techo_tiempo": techo_tiempo,
            "K": K,
            "atr": atr,
        },
        index=df.index,
    )
    return out


def generate_signals(df, vol_budget, disc_min, stop_atr):
    vol_budget = int(vol_budget)
    n = len(df)
    idx = df.index

    ind = indicators(df, vol_budget, disc_min, stop_atr)
    techo_vol = ind["techo_vol"]
    techo_tiempo = ind["techo_tiempo"]
    atr = ind["atr"]

    # Condicion de ruptura: el cierre supera el techo del reloj de volumen,
    # y ese techo (que solo puede ser mas alto cuando el reloj de volumen se
    # estiro hacia atras) supera al techo nominal por al menos disc_min.
    raw_signal = (
        techo_vol.notna()
        & techo_tiempo.notna()
        & (df["close"] > techo_vol)
        & (techo_vol > techo_tiempo * (1.0 + disc_min))
    )
    raw_arr = raw_signal.values

    hour_arr = idx.hour.values if hasattr(idx, "hour") else np.full(n, -1)

    # La entrada se ejecuta al open de t+1; si t+1 es la barra de las 00:00
    # del broker (t es la barra de las 20:00), la senal se descarta.
    entry_sig_arr = np.zeros(n, dtype=bool)
    for t in range(n - 1):
        if raw_arr[t]:
            nxt = t + 1
            if hour_arr[nxt] == 0:
                continue
            entry_sig_arr[nxt] = True

    entries = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    open_arr = df["open"].values.astype(float)
    high_arr = df["high"].values.astype(float)
    low_arr = df["low"].values.astype(float)
    atr_arr = atr.values

    in_pos = False
    stop_price = None
    target_price = None
    hold_count = 0

    i = 0
    while i < n:
        if not in_pos:
            if entry_sig_arr[i]:
                t_idx = i - 1  # barra cerrada t usada para fijar el riesgo
                if t_idx >= 0 and not np.isnan(atr_arr[t_idx]) and not np.isnan(open_arr[i]):
                    risk = stop_atr * atr_arr[t_idx]
                    if risk > 0:
                        entry_price = open_arr[i]
                        stop_price = entry_price - risk
                        target_price = entry_price + 2.2 * risk
                        entries.iloc[i] = True
                        in_pos = True
                        hold_count = 1  # la barra de entrada cuenta como barra 1
            i += 1
            continue
        else:
            hold_count += 1
            hit_stop = low_arr[i] <= stop_price
            hit_target = high_arr[i] >= target_price
            hit_time = hold_count >= 18

            if hit_stop or hit_target or hit_time:
                exit_i = i
                h = hour_arr[i]
                if (hit_stop or hit_target) and h == 0 and (i + 1) < n:
                    # toque de stop/objetivo en la barra 00:00 -> se ejecuta
                    # al open de la barra 04:00 (la siguiente).
                    exit_i = i + 1
                elif hit_time and h == 20 and (i + 1) < n:
                    # tope de tenencia que cae al cierre de la barra 20:00 ->
                    # se ejecuta al open de la barra 04:00 (la siguiente).
                    exit_i = i + 1

                if exit_i < n:
                    exits.iloc[exit_i] = True
                in_pos = False
            i += 1

    return entries, exits