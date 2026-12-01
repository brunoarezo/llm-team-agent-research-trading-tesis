import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_len": (50, 150, "int"),
    "drop_k": (1.0, 3.5, "float"),
    "spike_q": (1.0, 3.0, "float"),
    "ctx_len": (200, 600, "int"),
    "inval_k": (0.5, 3.0, "float"),
}


def indicators(df, vol_len, drop_k, spike_q, ctx_len, inval_k):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    log_ret = np.log(close / close.shift(1))

    # sigma de los retornos, calculada sobre barras cerradas anteriores (shift(1))
    sigma = log_ret.rolling(vol_len).std().shift(1)

    # mediana de volumen de las ultimas vol_len barras (excluyendo la actual)
    vol_median = volume.rolling(vol_len).median().shift(1)

    # media larga de contexto (excluyendo la barra actual, se evalua sobre el close actual)
    ctx_mean = close.rolling(ctx_len).mean()

    # ATR de 20 barras (Wilder simplificado con media movil)
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr20 = tr.rolling(20).mean()

    # barra de dislocacion: retorno log muy negativo y volumen de tics disparado
    is_dislocation = (log_ret < -drop_k * sigma) & (volume > spike_q * vol_median)

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["sigma"] = sigma
    out["vol_median"] = vol_median
    out["ctx_mean"] = ctx_mean
    out["atr20"] = atr20
    out["is_dislocation"] = is_dislocation.astype(float)
    return out


def generate_signals(df, vol_len, drop_k, spike_q, ctx_len, inval_k):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    ind = indicators(df, vol_len, drop_k, spike_q, ctx_len, inval_k)
    is_dislocation = ind["is_dislocation"].astype(bool)
    ctx_mean = ind["ctx_mean"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    conf_max = 3
    max_bars = 12

    dislocation_idx = np.flatnonzero(is_dislocation.to_numpy())

    open_arr = open_.to_numpy()
    high_arr = high.to_numpy()
    low_arr = low.to_numpy()
    close_arr = close.to_numpy()
    volume_arr = volume.to_numpy()
    ctx_arr = ctx_mean.to_numpy()

    open_position = False
    active_exit_deadline = -1
    active_gap_high = np.nan
    active_stop_level = np.nan

    for d in dislocation_idx:
        # si ya hay una operacion abierta, no evaluamos nuevas dislocaciones
        # (se resolvera de forma secuencial mas abajo junto con las salidas)
        pass

    # Procesado secuencial: recorremos barras, gestionando estado de señal pendiente y posicion abierta
    pending_search_end = -1  # ultima barra (inclusive) donde aun se busca confirmacion
    dislocation_high = np.nan
    dislocation_volume = np.nan
    searching = False

    position_open = False
    exit_deadline = -1
    gap_high = np.nan
    stop_level = np.nan

    for i in range(n):
        # Gestion de salida si hay posicion abierta (se evalua con datos de la barra i, cerrada)
        if position_open:
            if close_arr[i] > gap_high:
                exits.iloc[i] = True
                position_open = False
            elif close_arr[i] < stop_level:
                exits.iloc[i] = True
                position_open = False
            elif i >= exit_deadline:
                exits.iloc[i] = True
                position_open = False
            # continua sin buscar nuevas señales mientras hay posicion abierta
            continue

        # Si estamos buscando confirmacion tras una dislocacion
        if searching:
            is_conf = (close_arr[i] > open_arr[i]) and (volume_arr[i] < dislocation_volume)
            context_ok = (not np.isnan(ctx_arr[i])) and (close_arr[i] > ctx_arr[i])
            if is_conf and context_ok:
                # entrada en la apertura de la barra siguiente
                entry_idx = i + 1
                if entry_idx < n:
                    entries.iloc[entry_idx] = True
                    position_open = True
                    gap_high = dislocation_high
                    stop_level = low_arr[i] - inval_k * ind["atr20"].iloc[i]
                    exit_deadline = min(entry_idx + max_bars, n - 1)
                searching = False
            elif i >= pending_search_end:
                # caduca la señal
                searching = False
            # si no se ha confirmado y no ha caducado, sigue buscando en barras siguientes
            continue

        # Si no hay busqueda activa ni posicion, evaluar si esta barra es dislocacion
        if is_dislocation.iloc[i]:
            searching = True
            pending_search_end = i + conf_max
            dislocation_high = high_arr[i]
            dislocation_volume = volume_arr[i]

    entries = entries.fillna(False)
    exits = exits.fillna(False)
    return entries, exits