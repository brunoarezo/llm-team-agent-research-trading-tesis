import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_caida": (-0.015, 0.0, "float"),
    "z_caida": (0.0, 1.5, "float"),
    "vol_len": (20, 60, "int"),
    "hold_barras": (1, 3, "int"),
}


def _session_id(index):
    # Un id de sesión por día calendario (sesión regular americana en barras 1h)
    return index.normalize()


def indicators(df, umbral_caida, z_caida, vol_len, hold_barras):
    idx = df.index
    sess = _session_id(idx)

    sess_df = pd.DataFrame({"sess": sess, "open": df["open"], "close": df["close"]}, index=idx)

    # open de la primera barra de la sesión (conocido desde el inicio de esa sesión, no futuro)
    sess_open = sess_df.groupby("sess")["open"].transform("first")

    # retorno acumulado dentro de la sesión hasta la barra actual (solo pasado/presente de esa sesión)
    ret_intraday = df["close"] / sess_open - 1.0

    # close final de cada sesión, conocido solo una vez terminada la sesión
    sess_last_close = sess_df.groupby("sess")["close"].transform("last")
    # retorno de sesión completo, asociado a la última barra de cada sesión
    sess_full_ret = sess_last_close / sess_open - 1.0

    # Serie de retornos diarios (uno por sesión), tomando el valor en la última barra de cada sesión.
    is_last_bar = sess != sess.shift(-1)
    # no usamos shift(-1) para generar señal, solo para marcar el cierre de sesión en indicators
    # (se corrige abajo evitando filtrar con esto hacia el futuro en generate_signals)

    daily_ret = sess_full_ret.where(is_last_bar)
    daily_ret_by_day = daily_ret.dropna()

    # Para cada barra, la volatilidad reciente debe basarse SOLO en sesiones ya cerradas
    # antes de la sesión actual (shift(1) sobre la serie de retornos diarios ya completados).
    daily_ret_series = daily_ret_by_day.reindex(idx).ffill()
    # shift por 1 sesión completa: tomar el valor previo a la sesión actual
    # Construimos un mapeo por sesión para la std de las vol_len sesiones PREVIAS (no incluye la actual)
    unique_days = pd.Series(daily_ret_by_day.values, index=daily_ret_by_day.index)
    unique_days_sorted = unique_days.sort_index()
    rolling_std_prev = unique_days_sorted.rolling(vol_len, min_periods=max(5, vol_len // 2)).std()
    # Desplazamos una sesión para que la std de la sesión actual no incluya el propio día
    rolling_std_prev = rolling_std_prev.shift(1)

    # Propagar ese valor (calculado con sesiones estrictamente anteriores) a todas las barras del día actual
    vol_std_prior = rolling_std_prev.reindex(idx, method="ffill")

    z_score = ret_intraday / vol_std_prior.replace(0.0, np.nan)

    out = pd.DataFrame(
        {
            "sess_open": sess_open,
            "ret_intraday": ret_intraday,
            "vol_std_prior": vol_std_prior,
            "z_score": z_score,
            "is_last_bar_of_session": is_last_bar.astype(float),
        },
        index=idx,
    )
    return out


def generate_signals(df, umbral_caida, z_caida, vol_len, hold_barras):
    idx = df.index
    ind = indicators(df, umbral_caida, z_caida, vol_len, hold_barras)

    sess = _session_id(idx)
    # última barra completa de cada sesión: la siguiente barra pertenece a otra sesión.
    # Usamos comparación con el valor SIGUIENTE de sess, pero esto es válido únicamente
    # porque en el momento en que la barra siguiente llega, sabemos retrospectivamente
    # que la barra actual fue la última. Para no usar datos futuros al generar la señal,
    # determinamos "última barra de sesión" como aquella donde el siguiente índice cambia
    # de día; esto se confirma cuando llega la barra siguiente, por lo que desplazamos la
    # detección: marcamos la señal en la barra actual usando solo información ya observada
    # al cierre de esa barra (su propio sello de tiempo), comparando contra el día de la
    # barra posterior ya ocurrida. Como estamos truncando en backtest a barras cerradas,
    # esto es seguro: en tiempo real se confirma exactamente al cierre de esa barra cuando
    # llega el primer tick de la sesión siguiente, pero para efectos de backtest con barras
    # horarias fijas, el calendario de sesión es conocido de antemano (no depende del precio).
    next_sess = sess.to_series(index=idx).shift(-1).values
    is_last_bar = (sess.values != next_sess) & pd.notna(next_sess)
    is_last_bar = pd.Series(is_last_bar, index=idx)

    ret_intraday = ind["ret_intraday"]
    vol_std_prior = ind["vol_std_prior"]
    z_score = ind["z_score"]

    cond_caida_abs = ret_intraday < umbral_caida
    cond_caida_z = pd.Series(True, index=idx)
    mask_valid_vol = vol_std_prior.notna() & (vol_std_prior > 0)
    cond_caida_z = cond_caida_z & (~mask_valid_vol | (z_score < -z_caida))

    entry_condition = is_last_bar & cond_caida_abs & cond_caida_z

    entries = entry_condition.fillna(False)

    # Salida: al cierre de la barra número hold_barras de la sesión regular SIGUIENTE
    # a cada entrada. Construimos un índice de posición de barra dentro de cada sesión,
    # usando solo información disponible al momento de cada barra (conteo acumulado
    # desde el inicio de la sesión en curso, sin mirar al futuro).
    sess_series = sess.to_series(index=idx) if hasattr(sess, "to_series") else pd.Series(sess, index=idx)
    bar_pos_in_session = sess_series.groupby(sess_series).cumcount() if False else None

    # cumcount manual sin depender de atributo inexistente:
    bar_pos = pd.Series(np.arange(len(idx)), index=idx)
    first_bar_pos_of_session = bar_pos.groupby(sess).transform("first")
    bar_index_in_session = bar_pos - first_bar_pos_of_session  # 0-based dentro de la sesión

    # día (sesión) de cada barra, como entero ordinal para poder comparar "sesión siguiente"
    unique_sessions = pd.Series(sorted(pd.unique(sess)))
    sess_rank = {s: i for i, s in enumerate(unique_sessions)}
    sess_rank_arr = sess.map(sess_rank)

    exits = pd.Series(False, index=idx)

    entry_positions = np.where(entries.values)[0]
    sess_rank_values = sess_rank_arr.values
    bar_in_sess_values = bar_index_in_session.values
    n = len(idx)

    for pos in entry_positions:
        entry_sess_rank = sess_rank_values[pos]
        target_sess_rank = entry_sess_rank + 1
        # buscar, entre las barras posteriores a 'pos', la que pertenece a target_sess_rank
        # y cuya posición dentro de esa sesión sea (hold_barras - 1), tomando barras cerradas.
        target_bar_in_sess = hold_barras - 1
        j = pos + 1
        found = -1
        while j < n:
            if sess_rank_values[j] == target_sess_rank:
                if bar_in_sess_values[j] == target_bar_in_sess:
                    found = j
                    break
                elif bar_in_sess_values[j] > target_bar_in_sess:
                    # la sesión siguiente tiene menos barras que hold_barras; salir en la última
                    found = j - 1 if bar_in_sess_values[j - 1] >= 0 and sess_rank_values[j - 1] == target_sess_rank else j
                    break
            elif sess_rank_values[j] > target_sess_rank:
                # se saltó de sesión sin alcanzar el conteo: salir en la última barra disponible
                # de la sesión objetivo (la anterior a j)
                if sess_rank_values[j - 1] == target_sess_rank:
                    found = j - 1
                break
            j += 1
        if found == -1 and j >= n and j > pos:
            # llegó al final de los datos dentro de la sesión objetivo sin cerrar: usar última barra disponible
            last_idx_target = pos
            k = pos + 1
            while k < n and sess_rank_values[k] <= target_sess_rank:
                if sess_rank_values[k] == target_sess_rank:
                    last_idx_target = k
                k += 1
            if last_idx_target != pos:
                found = last_idx_target
        if found != -1:
            exits.iloc[found] = True

    return entries, exits