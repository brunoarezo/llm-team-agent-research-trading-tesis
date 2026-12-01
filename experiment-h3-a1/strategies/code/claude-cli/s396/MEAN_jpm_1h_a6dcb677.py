import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "umbral_gap": (-0.015, -0.0015, "float"),
    "mult_volumen": (0.8, 2.5, "float"),
    "sl_atr": (0.5, 3.0, "float"),
}


def _session_groups(df):
    # Agrupa barras por fecha de sesión (día calendario del índice).
    return df.index.normalize()


def indicators(df, umbral_gap, mult_volumen, sl_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]
    volume = df["volume"]

    session = _session_groups(df)

    # Cierre de la sesión anterior (constante dentro de cada sesión, calculado
    # solo con información ya conocida: el cierre de la última barra de la
    # sesión previa).
    prev_session_close = pd.Series(np.nan, index=df.index)
    # Marca de primera barra de cada sesión
    is_first_bar = pd.Series(False, index=df.index)
    # Posición de barra dentro de la sesión (0 = primera)
    bar_pos = pd.Series(0, index=df.index, dtype=int)

    unique_sessions = session.unique()
    last_close_prev = np.nan
    first_bar_open = {}
    first_bar_close = {}
    first_bar_volume = {}

    for i, sess in enumerate(unique_sessions):
        mask = session == sess
        idx_sess = df.index[mask]
        prev_session_close.loc[idx_sess] = last_close_prev
        bar_pos.loc[idx_sess] = range(len(idx_sess))
        is_first_bar.loc[idx_sess[0]] = True
        first_bar_open[sess] = open_.loc[idx_sess[0]]
        first_bar_close[sess] = close.loc[idx_sess[0]]
        first_bar_volume[sess] = volume.loc[idx_sess[0]]
        last_close_prev = close.loc[idx_sess[-1]]

    # Serie de gap de apertura: (apertura primera barra - cierre sesión previa)
    gap_pct = pd.Series(np.nan, index=df.index)
    for sess in unique_sessions:
        mask = session == sess
        idx_sess = df.index[mask]
        pc = prev_session_close.loc[idx_sess[0]]
        if pd.notna(pc) and pc != 0:
            gap_pct.loc[idx_sess] = (first_bar_open[sess] - pc) / pc

    # Recuperación de la primera barra: cierre > apertura de esa misma barra
    first_bar_recovery = pd.Series(np.nan, index=df.index)
    for sess in unique_sessions:
        mask = session == sess
        idx_sess = df.index[mask]
        rec = first_bar_close[sess] - first_bar_open[sess]
        first_bar_recovery.loc[idx_sess] = rec

    # Volumen de la primera barra, propagado a toda la sesión, y su media móvil
    # de las últimas 20 sesiones (usando solo primeras barras pasadas).
    first_bar_vol_series = pd.Series(
        {sess: first_bar_volume[sess] for sess in unique_sessions}
    )
    first_bar_vol_avg20 = first_bar_vol_series.rolling(window=20, min_periods=5).mean().shift(1)

    vol_ratio = pd.Series(np.nan, index=df.index)
    for sess in unique_sessions:
        mask = session == sess
        idx_sess = df.index[mask]
        avg20 = first_bar_vol_avg20.get(sess, np.nan)
        if pd.notna(avg20) and avg20 != 0:
            vol_ratio.loc[idx_sess] = first_bar_volume[sess] / avg20
        else:
            vol_ratio.loc[idx_sess] = np.nan

    # ATR de 20 barras (clásico, usando solo barras pasadas)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr20 = tr.rolling(window=20, min_periods=5).mean()

    gap_pct_filled = gap_pct.ffill()
    first_bar_recovery_filled = first_bar_recovery.ffill()
    vol_ratio_filled = vol_ratio.ffill()
    prev_session_close_filled = prev_session_close.ffill()

    out = pd.DataFrame(
        {
            "gap_pct": gap_pct_filled,
            "first_bar_recovery": first_bar_recovery_filled,
            "vol_ratio": vol_ratio_filled,
            "atr20": atr20,
            "prev_session_close": prev_session_close_filled,
            "bar_pos": bar_pos,
        },
        index=df.index,
    )
    return out


def generate_signals(df, umbral_gap, mult_volumen, sl_atr):
    close = df["close"]
    ind = indicators(df, umbral_gap, mult_volumen, sl_atr)
    session = _session_groups(df)

    bar_pos = ind["bar_pos"]
    gap_pct = ind["gap_pct"]
    first_bar_recovery = ind["first_bar_recovery"]
    vol_ratio = ind["vol_ratio"]
    atr20 = ind["atr20"]
    prev_session_close = ind["prev_session_close"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan
    entry_session = None

    unique_sessions = session.unique()
    session_last_idx = {}
    for sess in unique_sessions:
        idx_sess = df.index[session == sess]
        session_last_idx[sess] = idx_sess[-1]

    for i in range(n):
        idx = df.index[i]
        sess = session[i]
        pos_in_sess = bar_pos.iloc[i]

        if not in_position:
            # Entrar al inicio de la SEGUNDA barra de la sesión (pos_in_sess == 1)
            if pos_in_sess == 1:
                cond_gap = gap_pct.iloc[i] < umbral_gap
                cond_recovery = first_bar_recovery.iloc[i] > 0
                cond_volume = vol_ratio.iloc[i] > mult_volumen
                if cond_gap and cond_recovery and cond_volume and not math.isnan(atr20.iloc[i]):
                    entries.iloc[i] = True
                    in_position = True
                    entry_price = close.iloc[i]
                    entry_session = sess
        else:
            # Gestión de salida mientras seguimos en la misma sesión de entrada
            is_last_bar_of_session = idx == session_last_idx.get(entry_session, None)
            gap_filled = close.iloc[i] >= prev_session_close.iloc[i]
            atr_val = atr20.iloc[i]
            stop_hit = (not math.isnan(atr_val)) and (
                close.iloc[i] <= entry_price - sl_atr * atr_val
            )

            if is_last_bar_of_session or gap_filled or stop_hit:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                entry_session = None

    return entries, exits