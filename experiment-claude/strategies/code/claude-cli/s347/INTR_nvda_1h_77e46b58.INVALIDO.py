import pandas as pd
import numpy as np

PARAM_SPACE = {
    "close_pos": (0.1, 0.45, "float"),
    "vol_mult": (1.2, 3.5, "float"),
    "range_mult": (0.8, 2.5, "float"),
    "atr_len": (5, 30, "int"),
    "gap_stop": (0.5, 2.5, "float"),
}


def _session_id(index):
    return pd.Series(index.date, index=index)


def indicators(df, close_pos, vol_mult, range_mult, atr_len, gap_stop):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    sess = _session_id(df.index)

    # High/low de la sesión en curso usando solo barras ya cerradas (incluye la actual)
    sess_high = high.groupby(sess).cummax()
    sess_low = low.groupby(sess).cummin()

    sess_range = sess_high - sess_low
    close_position = (close - sess_low) / sess_range.replace(0, np.nan)

    # Mediana de volumen de las barras anteriores de la MISMA sesión (sin incluir la actual)
    vol_by_sess = volume.groupby(sess)
    vol_cum_count = vol_by_sess.cumcount()
    # mediana expandida excluyendo la barra actual: usamos cumsum/cumcount aproximando con
    # mediana de las barras previas via transform expanding shift
    def _prev_median(s):
        return s.shift(1).expanding(min_periods=1).median()

    prev_median_vol = vol_by_sess.transform(_prev_median)
    vol_ratio = volume / prev_median_vol.replace(0, np.nan)

    # True range diario clásico para ATR, calculado solo con datos pasados (shift(1) en close previo)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()

    range_ratio = sess_range / atr.replace(0, np.nan)

    # Primera barra de cada sesión (para detectar gaps de apertura al día siguiente)
    is_first_bar = vol_cum_count == 0
    # Cierre de la última barra observada de la sesión anterior (para medir el gap)
    prev_session_last_close = close.where(~is_first_bar.shift(1).fillna(True)).ffill().shift(1)
    # Aproximación más simple y robusta: último close antes de iniciar la sesión actual
    last_close_before_session = close.shift(1).where(is_first_bar).ffill()

    gap = (open_ := df["open"]) - last_close_before_session
    gap_atr = gap / atr.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["sess_high"] = sess_high
    out["sess_low"] = sess_low
    out["close_position"] = close_position
    out["vol_ratio"] = vol_ratio
    out["atr"] = atr
    out["range_ratio"] = range_ratio
    out["is_first_bar"] = is_first_bar.astype(float)
    out["bar_count_in_session"] = vol_cum_count.astype(float)
    out["gap_atr"] = gap_atr
    return out


def generate_signals(df, close_pos, vol_mult, range_mult, atr_len, gap_stop):
    ind = indicators(df, close_pos, vol_mult, range_mult, atr_len, gap_stop)
    close = df["close"]

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    sess = _session_id(df.index)
    bars_per_session = sess.groupby(sess).transform("count")

    # Barra de entrada candidata: última barra cerrada de la sesión (cierre deprimido + pico de volumen + no-noticia)
    is_last_bar_of_session = (
        ind["bar_count_in_session"] == (bars_per_session - 1).reindex(ind.index).values
    )

    depressed_close = ind["close_position"] < close_pos
    volume_spike = ind["vol_ratio"] > vol_mult
    no_news = ind["range_ratio"] < range_mult
    atr_ready = ind["atr"].notna()

    entry_signal = (
        is_last_bar_of_session & depressed_close & volume_spike & no_news & atr_ready
    )
    entries = entry_signal.fillna(False)

    # Salida: en la barra hold_bars (fija en 1: primer cierre siguiente sesión donde se decide)
    # Se usa una regla simple de salida por tiempo: cerrar en la última barra de la
    # sesión siguiente a la entrada, o antes si hay gap fuerte en contra en la primera barra.
    entry_idx_positions = np.flatnonzero(entries.to_numpy())

    first_bar_flag = ind["is_first_bar"].to_numpy().astype(bool)
    gap_atr_vals = ind["gap_atr"].to_numpy()
    n = len(df)

    exits_arr = np.zeros(n, dtype=bool)

    for pos in entry_idx_positions:
        # localizar la siguiente sesión: avanzar hasta encontrar el inicio de la próxima sesión
        j = pos + 1
        while j < n and not first_bar_flag[j]:
            j += 1
        if j >= n:
            continue  # no hay sesión siguiente disponible en los datos

        # chequeo de gap fuerte en contra en la primera barra de la sesión siguiente
        gap_val = gap_atr_vals[j]
        if not np.isnan(gap_val) and gap_val < -gap_stop:
            exits_arr[j] = True
            continue

        # si no hay stop por gap, salir en el cierre de esa misma primera barra
        # (hold_bars=1 -> captura el reprecio de apertura inmediato)
        exits_arr[j] = True

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits