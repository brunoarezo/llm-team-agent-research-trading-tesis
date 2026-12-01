import pandas as pd
import numpy as np

PARAM_SPACE = {
    "gap_min": (0.3, 3.0, "float"),
    "vol_n": (10, 60, "int"),
    "trend_n": (10, 100, "int"),
    "hold_bars": (1, 8, "int"),
}


def _session_id(index):
    # Un id creciente por cada sesion de trading (agrupa por fecha del calendario local del indice)
    return pd.Series(index.date, index=index)


def _first_bar_of_session_mask(index):
    sess = _session_id(index)
    return sess.ne(sess.shift(1)).fillna(True).values


def indicators(df, gap_min, vol_n, trend_n, hold_bars):
    close = df["close"]
    open_ = df["open"]

    # Retornos de barra a barra (para volatilidad realizada, sin mirar al futuro)
    ret = close.pct_change()
    realized_vol = ret.rolling(vol_n, min_periods=vol_n).std()

    # Media movil de tendencia sobre el close actual (sin desplazamientos futuros)
    trend_ma = close.rolling(trend_n, min_periods=trend_n).mean()

    # Marca de primera barra de cada sesion (barra de apertura tras el corte diario mas largo)
    is_session_open = pd.Series(_first_bar_of_session_mask(df.index), index=df.index)

    # Cierre de la ultima barra de la sesion anterior: el valor de close en la barra
    # inmediatamente previa a la barra de apertura (dato ya conocido al llegar esa barra)
    prev_session_close = close.shift(1)

    # Hueco de apertura, expresado en unidades de volatilidad realizada (positivo = alcista, negativo = bajista)
    gap = open_ - prev_session_close
    gap_in_vol_units = gap / (realized_vol * prev_session_close)

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["realized_vol"] = realized_vol
    out["trend_ma"] = trend_ma
    out["is_session_open"] = is_session_open.astype(float)
    out["prev_session_close"] = prev_session_close
    out["gap_in_vol_units"] = gap_in_vol_units
    return out


def generate_signals(df, gap_min, vol_n, trend_n, hold_bars):
    close = df["close"]
    ind = indicators(df, gap_min, vol_n, trend_n, hold_bars)

    is_session_open = ind["is_session_open"] > 0.5
    gap_in_vol_units = ind["gap_in_vol_units"]
    trend_ma = ind["trend_ma"]
    prev_session_close = ind["prev_session_close"]

    valid = gap_in_vol_units.notna() & trend_ma.notna() & prev_session_close.notna()

    # Condicion de entrada: primera barra de la sesion, hueco bajista significativo
    # (gap_in_vol_units <= -gap_min) y el mercado no en descenso estructural
    # (close actual por encima de su media movil de trend_n barras).
    entry_condition = (
        is_session_open
        & (gap_in_vol_units <= -gap_min)
        & (close > trend_ma)
        & valid
    )

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    entry_cond_arr = entry_condition.values
    prev_close_arr = prev_session_close.values
    close_arr = close.values
    session_open_arr = is_session_open.values

    in_position = False
    entry_idx = -1
    ref_prev_close = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            gap_closed = close_arr[i] > ref_prev_close
            time_up = bars_held >= hold_bars
            # No se cierra en la propia barra de entrada; se evalua desde la barra siguiente
            if bars_held >= 1 and (gap_closed or time_up):
                exits[i] = True
                in_position = False
                ref_prev_close = np.nan

        # Una sola entrada por sesion: solo se evalua en la barra de apertura de sesion
        if session_open_arr[i] and not in_position and entry_cond_arr[i]:
            entries[i] = True
            in_position = True
            entry_idx = i
            ref_prev_close = prev_close_arr[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits