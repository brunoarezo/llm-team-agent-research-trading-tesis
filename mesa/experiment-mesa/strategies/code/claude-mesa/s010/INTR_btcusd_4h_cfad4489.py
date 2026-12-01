import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "w_scale": (80, 240, "int"),
    "hold_max": (36, 60, "int"),
    "z_entry": (1.0, 2.0, "float"),
    "stop_mult": (2.5, 4.5, "float"),
}


def _hour(idx):
    return idx.hour


def indicators(df, w_scale, hold_max, z_entry, stop_mult):
    close = df["close"]
    open_ = df["open"]

    log_ret_bar = np.log(close / close.shift(1))
    log_ret_bar = log_ret_bar.replace([np.inf, -np.inf], np.nan)

    # s: media de |log retorno| sobre w_scale barras ESTRICTAMENTE anteriores
    # al cierre de la barra actual -> usamos abs(log_ret_bar).shift(1).rolling(w_scale).mean()
    abs_ret = log_ret_bar.abs()
    s = abs_ret.shift(1).rolling(window=w_scale, min_periods=w_scale).mean()

    # r de la barra: log(cierre/apertura) de la MISMA barra (no futuro, usa solo
    # datos de esa misma barra, disponibles en su cierre)
    r_bar = np.log(close / open_)
    r_bar = r_bar.replace([np.inf, -np.inf], np.nan)

    z = r_bar / s

    hours = pd.Series(_hour(df.index), index=df.index)
    is_1600 = (hours == 16)

    out = pd.DataFrame(index=df.index)
    out["s"] = s
    out["r_bar"] = r_bar
    out["z"] = z
    out["is_1600"] = is_1600
    return out


def generate_signals(df, w_scale, hold_max, z_entry, stop_mult):
    n = len(df)
    close = df["close"].values
    open_ = df["open"].values
    idx = df.index

    ind = indicators(df, w_scale, hold_max, z_entry, stop_mult)
    s = ind["s"].values
    z = ind["z"].values
    is_1600 = ind["is_1600"].values
    hours = _hour(idx)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    # Mapa posicion -> es barra de 16:00 valida (z, s definidos)
    valid_1600 = is_1600 & ~np.isnan(z) & ~np.isnan(s)

    # Indices de todas las barras de 16:00 validas, en orden
    idx_1600 = np.where(valid_1600)[0]

    # Evento (primer cruce) en cada barra de 16:00: z>=z_entry y la sesion
    # disponible anterior (barra 16:00 anterior en la lista idx_1600) tuvo z<z_entry
    event_at = np.zeros(n, dtype=bool)
    for k in range(1, len(idx_1600)):
        cur = idx_1600[k]
        prev = idx_1600[k - 1]
        if z[cur] >= z_entry and z[prev] < z_entry:
            event_at[cur] = True

    in_position = False
    entry_bar = -1
    entry_price_level = np.nan  # log(open_entrada) para calcular stop
    s_entrada = np.nan
    pending_entry_signal_bar = -1  # barra de evento 16:00 pendiente de ejecutar
    pending_exit_bar_from_hold = -1

    i = 0
    while i < n:
        # Gestion de entrada pendiente: si hay evento en barra de 16:00 y estamos planos
        if not in_position and pending_entry_signal_bar == -1 and event_at[i]:
            pending_entry_signal_bar = i

        if not in_position and pending_entry_signal_bar != -1:
            # determinar la barra de ejecucion: primera apertura operable posterior
            # la señal fue detectada en la barra de 16:00 (indice j=pending_entry_signal_bar)
            # ejecucion en barra j+1 si esa no es 00:00; si es 00:00 se salta a la siguiente
            j = pending_entry_signal_bar
            exec_bar = j + 1
            while exec_bar < n and hours[exec_bar] == 0:
                exec_bar += 1
            if exec_bar == i and exec_bar < n:
                # candidata de ejecucion en esta barra
                s_frozen = s[j]
                if not np.isnan(s_frozen):
                    entry_open_log = np.log(open_[exec_bar])
                    # verificar cancelacion: si la apertura de entrada ya cumple
                    # la condicion de salida por stop (usando el propio precio de
                    # apertura como "cierre" de referencia instantanea no aplica;
                    # la cancelacion se define sobre el cierre que dispara el stop,
                    # pero en apertura evaluamos log(open/open)=0, nunca <= -stop_mult*s
                    # por tanto nunca se cancela por esta via). Mantenemos el check
                    # por completitud conceptual.
                    cond_cancel = 0.0 <= -stop_mult * s_frozen
                    if not cond_cancel:
                        entries[exec_bar] = True
                        in_position = True
                        entry_bar = exec_bar
                        entry_price_level = entry_open_log
                        s_entrada = s_frozen
                    pending_entry_signal_bar = -1
                else:
                    pending_entry_signal_bar = -1
            elif exec_bar < i:
                # ya deberia haberse ejecutado antes; limpiar (caso borde)
                pending_entry_signal_bar = -1

        if in_position:
            bars_held = i - entry_bar
            stop_hit = False
            if i > entry_bar:
                log_ret_from_entry = np.log(close[i] / math.exp(entry_price_level))
                if log_ret_from_entry <= -stop_mult * s_entrada:
                    stop_hit = True

            hold_hit = bars_held >= hold_max

            if stop_hit or hold_hit:
                # ejecutar salida en la primera barra operable posterior (si i es 00:00, posponer)
                exec_exit = i + 1
                # la condicion de salida se evalua en el cierre de la barra i;
                # si esa barra i es la de 00:00, la liquidacion se ejecuta en la
                # apertura de la barra siguiente operable (04:00), es decir i+1
                # ya que 00:00 nunca es seguida por otra 00:00 en timeframe 4h.
                if exec_exit < n:
                    exits[exec_exit] = True
                    in_position = False
                    entry_bar = -1
                    entry_price_level = np.nan
                    s_entrada = np.nan
                else:
                    # no hay barra siguiente; se marca salida en la ultima barra disponible
                    exits[i] = True if i == n - 1 else exits[i]
                    in_position = False

        i += 1

    entries_s = pd.Series(entries, index=idx)
    exits_s = pd.Series(exits, index=idx)
    return entries_s, exits_s