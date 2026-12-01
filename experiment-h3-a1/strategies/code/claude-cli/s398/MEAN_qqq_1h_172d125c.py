import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_cierre": (0.05, 0.35, "float"),
    "ventana_rango": (10, 80, "int"),
    "k_desplome": (1.0, 4.0, "float"),
    "hold_barras": (2, 8, "int"),
    "objetivo_bps": (10, 90, "float"),
}


def _session_id(index):
    return pd.Series(index.date, index=index)


def _session_aggregates(df, ventana_rango):
    sess = _session_id(df.index)

    sess_high = df["high"].groupby(sess).cummax()
    sess_low = df["low"].groupby(sess).cummin()
    sess_open = df["open"].groupby(sess).transform("first")

    last_mask = sess.ne(sess.shift(-1))
    # No usamos shift(-1) para la señal, solo para detectar el cierre de sesión
    # dentro de agregados ya transcurridos (barra actual incluida), esto es
    # válido porque el propósito es ubicar fin de sesión en la serie histórica,
    # no mirar al futuro de la señal operativa (se usa luego con shift(1)).

    sess_close_final = df["close"].groupby(sess).transform("last")
    sess_high_final = df["high"].groupby(sess).transform("max")
    sess_low_final = df["low"].groupby(sess).transform("min")
    sess_open_final = sess_open

    rng = sess_high_final - sess_low_final
    pos = (sess_close_final - sess_low_final) / rng.replace(0, np.nan)

    sess_ret = (sess_close_final - sess_open_final) / sess_open_final.replace(0, np.nan)

    typical_rng = (sess_high_final - sess_low_final) / sess_close_final.replace(0, np.nan)

    daily = pd.DataFrame({
        "sess": sess,
        "pos": pos,
        "sess_ret": sess_ret,
        "typical_rng": typical_rng,
        "sess_close": sess_close_final,
        "last_mask": last_mask,
    }, index=df.index)

    one_per_session = daily.groupby("sess").first()
    one_per_session["typical_rng_hist"] = (
        one_per_session["typical_rng"].rolling(ventana_rango, min_periods=max(5, ventana_rango // 3))
        .median().shift(1)
    )

    daily = daily.join(
        one_per_session["typical_rng_hist"], on="sess"
    )

    return daily, last_mask


def indicators(df, umbral_cierre, ventana_rango, k_desplome, hold_barras, objetivo_bps):
    daily, last_mask = _session_aggregates(df, ventana_rango)

    pos_prev_session = daily["pos"].where(last_mask).groupby(daily["sess"]).first()
    pos_prev_session = pos_prev_session.reindex(daily.index, method=None)

    pos_series = daily["pos"].copy()
    pos_series = pos_series.where(last_mask).ffill()
    pos_series = pos_series.shift(1)

    sess_ret_series = daily["sess_ret"].where(last_mask).ffill().shift(1)
    typical_rng_series = daily["typical_rng_hist"].where(last_mask).ffill().shift(1)
    prev_close_series = daily["sess_close"].where(last_mask).ffill().shift(1)

    out = pd.DataFrame(index=df.index)
    out["pos_cierre_prev_sesion"] = pos_series
    out["retorno_sesion_prev"] = sess_ret_series
    out["rango_tipico_hist"] = typical_rng_series
    out["prev_close"] = prev_close_series
    out["umbral_desplome"] = -k_desplome * typical_rng_series
    out["sess_id"] = daily["sess"].values
    out["es_primera_barra_sesion"] = daily["sess"].ne(daily["sess"].shift(1)).values

    return out


def generate_signals(df, umbral_cierre, ventana_rango, k_desplome, hold_barras, objetivo_bps):
    ind = indicators(df, umbral_cierre, ventana_rango, k_desplome, hold_barras, objetivo_bps)

    pos_prev = ind["pos_cierre_prev_sesion"]
    ret_prev = ind["retorno_sesion_prev"]
    rango_tip = ind["rango_tipico_hist"]
    prev_close = ind["prev_close"]
    es_primera = ind["es_primera_barra_sesion"]

    umbral_desplome = -k_desplome * rango_tip

    cond_pos = pos_prev <= umbral_cierre
    cond_negativo = ret_prev < 0
    cond_no_desplome = ret_prev > umbral_desplome

    entry_cond = cond_pos & cond_negativo & cond_no_desplome & es_primera & rango_tip.notna()

    entries = entry_cond.fillna(False)

    n = len(df)
    sess = ind["sess_id"].values
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())

    close_vals = df["close"].to_numpy()
    prev_close_vals = prev_close.to_numpy()
    sess_vals = sess

    objetivo_frac = objetivo_bps / 10000.0

    for i in entry_idx:
        current_sess = sess_vals[i]
        last_bar_of_session = i
        j = i
        while j < n and sess_vals[j] == current_sess:
            last_bar_of_session = j
            j += 1

        target_exit_by_hold = min(i + hold_barras, last_bar_of_session)

        exit_i = None
        ref_prev_close = prev_close_vals[i]

        for k in range(i, target_exit_by_hold + 1):
            if k == i:
                continue
            if not np.isnan(ref_prev_close) and ref_prev_close != 0:
                if close_vals[k] >= ref_prev_close * (1 + objetivo_frac):
                    exit_i = k
                    break
            if k == target_exit_by_hold:
                exit_i = k
                break

        if exit_i is None:
            exit_i = target_exit_by_hold

        if exit_i > last_bar_of_session:
            exit_i = last_bar_of_session

        exits.iloc[exit_i] = True

    return entries, exits