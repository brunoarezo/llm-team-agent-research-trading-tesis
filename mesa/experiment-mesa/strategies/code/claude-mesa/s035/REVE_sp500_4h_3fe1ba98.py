import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k_dip": (0.3, 2.0, "float"),
    "w_vol": (6, 40, "int"),
    "vol_cap": (0.4, 1.2, "float"),
    "hold_max": (6, 30, "int"),
}


def _is_bar_hour(df, hour):
    return df.index.hour == hour


def _next_open_shift(signal, df):
    """
    Dado un booleano evaluado al CIERRE de una barra, devuelve un booleano
    alineado a la barra en la que efectivamente se EJECUTA la orden en la
    apertura, respetando la postergación de la hora 00:00 -> 04:00.
    No usa información futura: solo desplaza hacia adelante (shift positivo)
    señales ya conocidas al cierre de la barra anterior.
    """
    # La señal se conoce al cierre de barra t; se ejecuta en t+1 (apertura).
    exec_at_next = signal.shift(1).fillna(False).astype(bool)

    hour = df.index.hour
    is_midnight = pd.Series(hour == 0, index=df.index)

    # Si la barra de ejecución natural (t+1) es la de hora 00:00, se
    # posterga una barra más (a la de hora 04:00), asumiendo que las barras
    # de 4h están ordenadas consecutivamente sin huecos de hora dentro de
    # una misma jornada (00 -> 04 son barras contiguas en el índice).
    postponed = exec_at_next & is_midnight
    final_exec = exec_at_next.copy()

    # Para las posiciones postergadas, el evento de ejecución se mueve una
    # barra más adelante (de la barra 00:00 a la barra 04:00 siguiente).
    final_exec = final_exec & (~postponed)
    final_exec = final_exec | postponed.shift(1).fillna(False).astype(bool)

    return final_exec.astype(bool)


def indicators(df, k_dip, w_vol, vol_cap, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # ATR(20) CONSTANTE (no es parámetro libre): True Range clásico.
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr20 = tr.rolling(window=20, min_periods=20).mean()
    atrpct = atr20 / close

    # r6: log-retorno de 6 barras cerradas (jornada de bróker), CONSTANTE.
    r6 = np.log(close / close.shift(6))

    # Varianza corta vs larga sobre log-retornos de barras cerradas.
    log_ret = np.log(close / close.shift(1))
    sigma_c = log_ret.rolling(window=w_vol, min_periods=w_vol).std(ddof=1)
    sigma_l = log_ret.rolling(window=4 * w_vol, min_periods=4 * w_vol).std(ddof=1)
    rv_ratio = sigma_c / sigma_l

    # SMA(20) de cierres de 4h, CONSTANTE (no es parámetro libre).
    sma20 = close.rolling(window=20, min_periods=20).mean()

    dip_threshold = -k_dip * atrpct

    out = pd.DataFrame(
        {
            "atrpct": atrpct,
            "r6": r6,
            "sigma_c": sigma_c,
            "sigma_l": sigma_l,
            "rv_ratio": rv_ratio,
            "sma20": sma20,
            "dip_threshold": dip_threshold,
            "vol_cap": vol_cap,
        },
        index=df.index,
    )
    return out


def generate_signals(df, k_dip, w_vol, vol_cap, hold_max):
    close = df["close"]
    ind = indicators(df, k_dip, w_vol, vol_cap, hold_max)

    r6 = ind["r6"]
    rv_ratio = ind["rv_ratio"]
    dip_threshold = ind["dip_threshold"]
    sma20 = ind["sma20"]

    # Condición de entrada evaluada al CIERRE de cada barra.
    cond_dip = r6 <= dip_threshold
    cond_vol = rv_ratio <= vol_cap
    entry_signal_close = (cond_dip & cond_vol).fillna(False)

    # Solo una posición abierta a la vez: se construye el estado de
    # posición de forma secuencial, respetando la regla de ejecución en
    # la apertura de la barra siguiente (con postergación de hora 00:00).

    n = len(df)
    hours = df.index.hour.values
    close_vals = close.values
    sma_vals = sma20.values
    entry_close_vals = entry_signal_close.values

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_bar_idx = None
    pending_entry_exec_idx = None  # índice de barra donde se ejecutará la entrada
    pending_exit_exec_idx = None  # índice de barra donde se ejecutará la salida (recuperación)

    def next_exec_idx(signal_close_idx):
        # La señal se conoce al cierre de la barra signal_close_idx; se
        # ejecuta en la apertura de la barra siguiente, con postergación
        # si esa barra siguiente cae en hora 00:00.
        exec_idx = signal_close_idx + 1
        if exec_idx >= n:
            return None
        if hours[exec_idx] == 0:
            exec_idx += 1
            if exec_idx >= n:
                return None
        return exec_idx

    for t in range(n):
        # Ejecutar entrada pendiente si corresponde a esta barra.
        if (not in_position) and pending_entry_exec_idx == t:
            entries[t] = True
            in_position = True
            entry_bar_idx = t
            pending_entry_exec_idx = None

        # Ejecutar salida pendiente (recuperación) si corresponde a esta barra.
        if in_position and pending_exit_exec_idx == t:
            exits[t] = True
            in_position = False
            entry_bar_idx = None
            pending_exit_exec_idx = None
            pending_exit_exec_idx = None

        # Tope de tenencia: si estamos en posición, calcular barra de
        # liquidación fija (hold_max múltiplo de 6 barras después de la
        # entrada) y ejecutar si coincide con t (y no se liquidó ya antes
        # por recuperación).
        if in_position and entry_bar_idx is not None:
            hold_exit_idx = entry_bar_idx + hold_max
            if hold_exit_idx < n and hours[hold_exit_idx] == 0:
                hold_exit_idx += 1
            if hold_exit_idx == t and not exits[t]:
                exits[t] = True
                in_position = False
                entry_bar_idx = None
                pending_exit_exec_idx = None

        # Evaluar condición de recuperación al CIERRE de la barra t, solo
        # si estamos en posición y aún no hay salida pendiente programada.
        if in_position and pending_exit_exec_idx is None and not np.isnan(sma_vals[t]):
            if close_vals[t] >= sma_vals[t]:
                nxt = next_exec_idx(t)
                if nxt is not None:
                    pending_exit_exec_idx = nxt

        # Evaluar condición de entrada al CIERRE de la barra t, solo si no
        # estamos en posición y no hay entrada pendiente ya programada.
        if (not in_position) and pending_entry_exec_idx is None:
            if entry_close_vals[t]:
                nxt = next_exec_idx(t)
                if nxt is not None:
                    pending_entry_exec_idx = nxt

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s