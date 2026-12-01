import numpy as np
import pandas as pd

PARAM_SPACE = {
    "gap_min": (0.0015, 0.012, "float"),
    "gap_max": (0.015, 0.06, "float"),
    "close_frac": (0.25, 0.85, "float"),
    "ext_frac": (0.4, 1.5, "float"),
    "max_bars": (3, 8, "int"),
}


def _session_ids(index):
    # Un id entero por fecha de sesión (asumiendo sesión regular EE. UU.)
    dates = pd.Series(index.date, index=index)
    change = dates.ne(dates.shift(1))
    sess_id = change.cumsum()
    return sess_id, dates


def _compute_base(df_a, df_b):
    common_idx = df_a.index.intersection(df_b.index)
    common_idx = common_idx.sort_values()

    close_a = df_a.loc[common_idx, "close"]
    close_b = df_b.loc[common_idx, "close"]

    r = np.log(close_a) - np.log(close_b)

    sess_id, dates = _session_ids(common_idx)

    # posición de la barra dentro de la sesión (0 = primera barra cerrada de la sesión)
    bar_pos = sess_id.groupby(sess_id).cumcount()

    # último valor de r de la sesión anterior: valor de r en la última barra
    # de cada sesión, propagado hacia adelante y luego desplazado una sesión.
    is_last_of_session = sess_id.ne(sess_id.shift(-1))
    last_r_of_session = r.where(is_last_of_session)
    # forward-fill solo con información pasada: en la barra actual, el último
    # valor conocido de "último cierre de sesión" es el de la sesión anterior
    # ya completada (no incluye la sesión en curso, porque is_last_of_session
    # solo es True al final de una sesión ya cerrada).
    prev_session_close_r = last_r_of_session.shift(1).ffill()

    # hueco relativo de apertura: solo definido en la primera barra cerrada
    # de cada sesión (bar_pos == 0)
    gap = pd.Series(np.nan, index=common_idx)
    first_mask = bar_pos.values == 0
    gap[first_mask] = r[first_mask] - prev_session_close_r[first_mask]
    # propagar el valor del hueco de la sesión a todas las barras de esa
    # sesión (es información ya conocida desde la primera barra cerrada,
    # nunca del futuro dentro de la sesión)
    gap = gap.groupby(sess_id).transform(lambda s: s.ffill())

    # r en la primera barra cerrada de la sesión (r0) y en la segunda (r1),
    # propagados dentro de la sesión una vez disponibles
    r0 = r.where(bar_pos.values == 0)
    r0 = r0.groupby(sess_id).transform(lambda s: s.ffill())

    r1 = r.where(bar_pos.values == 1)
    r1 = r1.groupby(sess_id).transform(lambda s: s.ffill())

    out = pd.DataFrame(
        {
            "r": r,
            "gap": gap,
            "bar_pos": bar_pos.values,
            "r0": r0,
            "r1": r1,
        },
        index=common_idx,
    )
    return out


def indicators(df_a, df_b, gap_min, gap_max, close_frac, ext_frac, max_bars):
    base = _compute_base(df_a, df_b)

    r = base["r"]
    gap = base["gap"]
    bar_pos = base["bar_pos"]
    r0 = base["r0"]
    r1 = base["r1"]

    # confirmación de absorción: r1 > r0 para hueco negativo (amzn barato que
    # ya retrocede hacia arriba) o r1 < r0 para hueco positivo (amzn caro que
    # ya retrocede hacia abajo). Expresado como retroceso con signo:
    # retroceso_temprano = (r1 - r0) con signo contrario al del hueco original
    early_retrace = r1 - r0

    gap_abs = gap.abs()
    in_band = (gap_abs >= gap_min) & (gap_abs <= gap_max)

    confirm_cheap = early_retrace > 0  # r sube tras el hueco negativo
    confirm_rich = early_retrace < 0  # r baja tras el hueco positivo

    # nivel de referencia de entrada = r0 (apertura efectiva de la primera
    # barra cerrada); objetivo y stop se definen sobre r0 + fracciones del gap
    target_long = r0 - close_frac * gap  # gap negativo -> target por encima de r0
    stop_long = r0 + ext_frac * gap  # gap negativo -> stop por debajo de r0 (extiende la caída)

    target_short = r0 - close_frac * gap  # gap positivo -> target por debajo de r0
    stop_short = r0 + ext_frac * gap  # gap positivo -> stop por encima de r0 (extiende la subida)

    out = pd.DataFrame(
        {
            "r": r,
            "gap": gap,
            "gap_abs": gap_abs,
            "bar_pos": bar_pos,
            "r0": r0,
            "r1": r1,
            "early_retrace": early_retrace,
            "in_band": in_band.astype(float),
            "confirm_cheap": confirm_cheap.astype(float),
            "confirm_rich": confirm_rich.astype(float),
            "target_long": target_long,
            "stop_long": stop_long,
            "target_short": target_short,
            "stop_short": stop_short,
        },
        index=r.index,
    )
    return out


def generate_signals(df_a, df_b, gap_min, gap_max, close_frac, ext_frac, max_bars):
    ind = indicators(df_a, df_b, gap_min, gap_max, close_frac, ext_frac, max_bars)
    idx = ind.index
    n = len(idx)

    r = ind["r"].values
    gap = ind["gap"].values
    bar_pos = ind["bar_pos"].values
    in_band = ind["in_band"].values.astype(bool)
    confirm_cheap = ind["confirm_cheap"].values.astype(bool)
    confirm_rich = ind["confirm_rich"].values.astype(bool)
    target_long = ind["target_long"].values
    stop_long = ind["stop_long"].values
    target_short = ind["target_short"].values
    stop_short = ind["stop_short"].values

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    # señal de entrada candidata: en la barra con bar_pos == 1 (segunda barra
    # cerrada de la sesión, donde ya se puede confirmar la absorción), se
    # entra en la APERTURA de la barra siguiente (bar_pos == 2). Esto cumple
    # "no usar información futura": la decisión se toma con datos cerrados de
    # bar_pos 0 y 1, y la ejecución ocurre en la barra siguiente.
    valid_gap = ~np.isnan(gap)
    cheap_cond = valid_gap & in_band & (gap <= -gap_min) & confirm_cheap & (bar_pos == 1)
    rich_cond = valid_gap & in_band & (gap >= gap_min) & confirm_rich & (bar_pos == 1)

    # desplazar la condición una barra hacia adelante para ejecutar en la
    # apertura de la barra siguiente (esto es shift(+1), no futuro)
    entry_long_raw = np.zeros(n, dtype=bool)
    entry_short_raw = np.zeros(n, dtype=bool)
    entry_long_raw[1:] = cheap_cond[:-1]
    entry_short_raw[1:] = rich_cond[:-1]

    in_position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_trade = 0
    entry_level = 0.0
    tgt = 0.0
    stp = 0.0
    position_opened_this_session = False
    current_sess_start_pos = None

    # para asegurar "una sola posición por sesión", rastreamos si ya hubo una
    # entrada en la sesión actual usando bar_pos: una nueva sesión empieza
    # cuando bar_pos vuelve a 0
    session_has_traded = False

    for i in range(n):
        if bar_pos[i] == 0:
            session_has_traded = False

        if in_position == 0:
            if entry_long_raw[i] and not session_has_traded:
                entries_long[i] = True
                in_position = 1
                bars_in_trade = 0
                entry_level = r[i]
                tgt = target_long[i - 1] if i > 0 else target_long[i]
                stp = stop_long[i - 1] if i > 0 else stop_long[i]
                session_has_traded = True
                continue
            elif entry_short_raw[i] and not session_has_traded:
                entries_short[i] = True
                in_position = -1
                bars_in_trade = 0
                entry_level = r[i]
                tgt = target_short[i - 1] if i > 0 else target_short[i]
                stp = stop_short[i - 1] if i > 0 else stop_short[i]
                session_has_traded = True
                continue
        else:
            bars_in_trade += 1
            if in_position == 1:
                hit_target = r[i] >= tgt
                hit_stop = r[i] <= stp
                hit_time = bars_in_trade >= max_bars
                if hit_target or hit_stop or hit_time:
                    exits_long[i] = True
                    in_position = 0
                    bars_in_trade = 0
            elif in_position == -1:
                hit_target = r[i] <= tgt
                hit_stop = r[i] >= stp
                hit_time = bars_in_trade >= max_bars
                if hit_target or hit_stop or hit_time:
                    exits_short[i] = True
                    in_position = 0
                    bars_in_trade = 0

    entries_long_s = pd.Series(entries_long, index=idx)
    exits_long_s = pd.Series(exits_long, index=idx)
    entries_short_s = pd.Series(entries_short, index=idx)
    exits_short_s = pd.Series(exits_short, index=idx)

    # asegurar exclusión mutua estricta entre entradas largo/corto
    both_entry = entries_long_s & entries_short_s
    if both_entry.any():
        entries_short_s = entries_short_s & ~both_entry

    return entries_long_s, exits_long_s, entries_short_s, exits_short_s