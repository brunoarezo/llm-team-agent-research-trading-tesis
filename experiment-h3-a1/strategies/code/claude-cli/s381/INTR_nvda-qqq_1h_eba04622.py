import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_atr": (5, 30, "int"),
    "k_drop": (0.5, 3.0, "float"),
    "k_rel": (0.002, 0.03, "float"),
    "hold_max": (2, 7, "int"),
}


def _session_date(df):
    # Fecha de sesión (sin hora), usada solo para agrupar bar/sesión. No usa
    # información futura: cada fila solo conoce su propia fecha.
    return pd.Series(df.index.date, index=df.index)


def _session_context(df_a, df_b, n_atr):
    sess_date = _session_date(df_a)

    # Apertura de sesión = open de la primera barra observada ese día.
    # transform('first') solo mira hacia atrás en el tiempo dentro del grupo
    # (la primera barra ya ocurrió antes o es la barra actual), nunca hacia
    # el futuro.
    session_open_a = df_a["open"].groupby(sess_date).transform("first")
    session_open_b = df_b["open"].groupby(sess_date).transform("first")

    # ATR causal: solo usa high/low actuales y el close de la barra anterior.
    prev_close = df_a["close"].shift(1)
    tr = pd.concat(
        [
            df_a["high"] - df_a["low"],
            (df_a["high"] - prev_close).abs(),
            (df_a["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(n_atr, min_periods=n_atr).mean()

    ret_a = (df_a["close"] - session_open_a) / session_open_a
    ret_b = (df_b["close"] - session_open_b) / session_open_b
    rel_drop = ret_a - ret_b

    drop_norm = (df_a["close"] - session_open_a) / atr

    # Posición de la barra dentro de la sesión, contada solo con lo visto
    # hasta el momento (cumcount es estrictamente causal: cuenta cuántas
    # barras de esa sesión ya pasaron, incluida la actual).
    bars_since_open = df_a.groupby(sess_date).cumcount()

    # Primera y última barra de la sesión regular identificadas por reloj
    # (horario fijo de mercado, conocido de antemano, no por agregados del
    # día completo que requerirían ver el futuro).
    hour = df_a.index.hour
    minute = df_a.index.minute
    is_first_bar = pd.Series((hour == 9) & (minute == 30), index=df_a.index)
    is_last_bar = pd.Series((hour == 15) & (minute == 30), index=df_a.index)

    out = pd.DataFrame(
        {
            "session_open_a": session_open_a,
            "session_open_b": session_open_b,
            "atr": atr,
            "ret_a": ret_a,
            "ret_b": ret_b,
            "rel_drop": rel_drop,
            "drop_norm": drop_norm,
            "bars_since_open": bars_since_open,
            "is_first_bar": is_first_bar,
            "is_last_bar": is_last_bar,
        },
        index=df_a.index,
    )
    return out


def indicators(df_a, df_b, n_atr, k_drop, k_rel, hold_max):
    ctx = _session_context(df_a, df_b, n_atr)
    ctx["k_drop_threshold"] = -k_drop
    ctx["k_rel_threshold"] = -k_rel
    return ctx


def generate_signals(df_a, df_b, n_atr, k_drop, k_rel, hold_max):
    ctx = _session_context(df_a, df_b, n_atr)

    idx = df_a.index
    n = len(idx)

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    drop_norm = ctx["drop_norm"].to_numpy()
    rel_drop = ctx["rel_drop"].to_numpy()
    close_a = df_a["close"].to_numpy()
    session_open_a = ctx["session_open_a"].to_numpy()
    is_first_bar = ctx["is_first_bar"].to_numpy()
    is_last_bar = ctx["is_last_bar"].to_numpy()

    in_position = False
    bars_held = 0

    for i in range(n):
        if not in_position:
            # No se entra en la primera ni en la última barra de sesión, y
            # solo con datos ya conocidos en la barra actual (cerrada).
            if (
                not is_first_bar[i]
                and not is_last_bar[i]
                and not math.isnan(drop_norm[i])
                and not math.isnan(rel_drop[i])
                and drop_norm[i] < -k_drop
                and rel_drop[i] < -k_rel
            ):
                entries_long[i] = True
                in_position = True
                bars_held = 0
            continue

        # Gestion de la posicion abierta
        bars_held += 1
        recovered = close_a[i] > session_open_a[i]
        timed_out = bars_held >= hold_max

        if is_last_bar[i] or recovered or timed_out:
            exits_long[i] = True
            in_position = False
            bars_held = 0

    entries_long = pd.Series(entries_long, index=idx)
    exits_long = pd.Series(exits_long, index=idx)
    entries_short = pd.Series(entries_short, index=idx)
    exits_short = pd.Series(exits_short, index=idx)

    return entries_long, exits_long, entries_short, exits_short