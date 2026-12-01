import pandas as pd
import numpy as np

PARAM_SPACE = {
    "close_frac": (0.15, 0.45, "float"),
    "k_shock": (0.5, 2.5, "float"),
    "vol_len": (10, 60, "int"),
    "hold_max": (1, 6, "int"),
    "atr_len": (5, 30, "int"),
}


def _session_id(index):
    return pd.Series(index.date, index=index)


def _atr(df, atr_len):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(atr_len, min_periods=atr_len).mean()


def indicators(df, close_frac, k_shock, vol_len, hold_max, atr_len):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    session = _session_id(df.index)
    # última barra observada de cada sesión hasta el momento (se confirma solo
    # al pasar a la sesión siguiente, sin mirar hacia adelante)
    next_session = session.shift(-1)  # esto usaría el futuro -> NO se usa para señal,
    # en su lugar detectamos el cambio de sesión mirando hacia atrás:
    # una barra es "primera de su sesión" si la sesión cambió respecto a la anterior.
    prev_session = session.shift(1)
    is_first_of_session = (session != prev_session)

    rng = (high - low).replace(0, np.nan)
    close_pos = (close - low) / rng  # posición del cierre dentro de su propio rango, con datos de la propia barra

    ret = close.pct_change()
    ret_std = ret.rolling(vol_len, min_periods=vol_len).std()

    weak_signal_raw = (close_pos < close_frac) & (ret < -k_shock * ret_std)

    atr = _atr(df, atr_len)

    out = pd.DataFrame(index=df.index)
    out["session"] = session.astype(str)
    out["is_first_of_session"] = is_first_of_session
    out["close_pos"] = close_pos
    out["ret"] = ret
    out["ret_std"] = ret_std
    out["weak_signal_raw"] = weak_signal_raw
    out["atr"] = atr
    return out


def generate_signals(df, close_frac, k_shock, vol_len, hold_max, atr_len):
    ind = indicators(df, close_frac, k_shock, vol_len, hold_max, atr_len)
    n = len(df)
    close = df["close"].values
    low = df["low"].values
    is_first = ind["is_first_of_session"].values
    weak_raw = ind["weak_signal_raw"].values
    atr = ind["atr"].values

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price_ref = np.nan  # cierre de la barra de entrada (última barra sesión previa)
    stop_level = np.nan
    bars_held = 0

    for i in range(n):
        # ¿esta barra es la primera de una nueva sesión?
        if is_first[i] and i > 0:
            prev_last_idx = i - 1
            # señal débil confirmada: la última barra cerrada de la sesión anterior
            weak_prev = weak_raw[prev_last_idx]

            if in_position:
                bars_held += 1
                # salida (a): ya recuperó el cierre de la barra de entrada
                if close[i] >= entry_price_ref:
                    exits[i] = True
                    in_position = False
                # salida (c): rompe stop basado en mínimo previo - 0.5*ATR
                elif not np.isnan(stop_level) and close[i] < stop_level:
                    exits[i] = True
                    in_position = False
                # salida (b): tiempo máximo de mantenimiento
                elif bars_held >= hold_max:
                    exits[i] = True
                    in_position = False

            # evaluar nueva entrada solo si no estamos en posición tras la salida
            if not in_position and weak_prev and not np.isnan(atr[prev_last_idx]):
                entries[i] = True
                in_position = True
                entry_price_ref = close[prev_last_idx]
                stop_level = low[prev_last_idx] - 0.5 * atr[prev_last_idx]
                bars_held = 0
        else:
            # dentro de la misma sesión: si estamos en posición y no salimos aún
            # (las salidas solo se evalúan en la primera barra de la sesión nueva,
            # según la especificación de la estrategia), no se hace nada.
            pass

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits