import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_z": (0.0, 2.5, "float"),
    "vol_len": (10, 100, "int"),
    "hold_barras": (1, 5, "int"),
}


def _m_overnight(df_a, df_b):
    """
    Para cada sesión alemana d calcula el retorno del sp500 ocurrido
    mientras el DAX estaba cerrado: desde el último cierre del sp500
    anterior (o igual) a la hora de cierre del contado alemán ese día,
    hasta el cierre regular del sp500 de ese mismo día calendario.
    Devuelve una Serie indexada por fecha (normalizada) del DAX.
    """
    close_a = df_a["close"].dropna().sort_index()
    close_b = df_b["close"].dropna().sort_index()

    day_a = close_a.index.normalize()
    day_b = close_b.index.normalize()

    # hora del último cierre de cada sesión alemana
    dax_close_time = close_a.groupby(day_a).apply(lambda s: s.index[-1])
    dax_days = pd.DatetimeIndex(dax_close_time.index)

    # cierre diario (regular) del sp500
    sp_daily_close = close_b.groupby(day_b).last()

    # cierre del sp500 vigente justo cuando cerró el DAX ese día (sin mirar futuro)
    anchor_vals = close_b.asof(pd.DatetimeIndex(dax_close_time.values))
    anchor = pd.Series(np.asarray(anchor_vals, dtype=float), index=dax_days)

    end = sp_daily_close.reindex(dax_days)

    m = end / anchor - 1.0
    m = m.replace([np.inf, -np.inf], np.nan)
    return m


def indicators(df_a, df_b, vol_len, umbral_z, hold_barras):
    m = _m_overnight(df_a, df_b)

    std_m = m.rolling(window=vol_len, min_periods=vol_len).std()
    z_m_raw = m / std_m.replace(0.0, np.nan)

    # lo que ocurrió en la sesión d se usa para disparar la entrada en d+1
    z_entry = z_m_raw.shift(1)
    std_entry = std_m.shift(1)
    m_entry = m.shift(1)

    idx = df_a.index
    day_of_bar = idx.normalize()

    out = pd.DataFrame(index=idx)
    out["m_overnight"] = pd.Series(day_of_bar.map(m_entry), index=idx)
    out["std_m"] = pd.Series(day_of_bar.map(std_entry), index=idx)
    out["z_m"] = pd.Series(day_of_bar.map(z_entry), index=idx)
    out["bar_rank"] = idx.to_series().groupby(day_of_bar).cumcount().values

    return out


def generate_signals(df_a, df_b, vol_len, umbral_z, hold_barras):
    ind = indicators(df_a, df_b, vol_len, umbral_z, hold_barras)
    z_m = ind["z_m"]
    bar_rank = ind["bar_rank"]
    day_of_bar = df_a.index.normalize()

    is_first_bar = bar_rank == 0
    is_exit_bar = bar_rank == hold_barras

    long_trigger = (is_first_bar & (z_m > umbral_z)).fillna(False)
    short_trigger = (is_first_bar & (z_m < -umbral_z)).fillna(False)

    entradas_largo = long_trigger & ~short_trigger
    entradas_corto = short_trigger & ~long_trigger

    # las salidas forzosas solo valen el día en que realmente hubo entrada
    has_long_entry = pd.Series(entradas_largo.values, index=day_of_bar).groupby(level=0).any()
    has_short_entry = pd.Series(entradas_corto.values, index=day_of_bar).groupby(level=0).any()

    long_entry_today = pd.Series(day_of_bar.map(has_long_entry), index=df_a.index).fillna(False)
    short_entry_today = pd.Series(day_of_bar.map(has_short_entry), index=df_a.index).fillna(False)

    salidas_largo = (is_exit_bar & long_entry_today).fillna(False)
    salidas_corto = (is_exit_bar & short_entry_today).fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto