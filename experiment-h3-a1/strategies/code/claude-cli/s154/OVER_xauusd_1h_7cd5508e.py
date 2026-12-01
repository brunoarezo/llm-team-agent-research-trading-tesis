import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (18, 23, "int"),
    "hora_salida": (5, 11, "int"),
    "umbral_caida": (0.5, 4.0, "float"),
    "ventana_vol": (10, 40, "int"),
}


def _session_returns(df, hora_entrada, hora_salida):
    idx = df.index
    dates = idx.normalize() if hasattr(idx, "normalize") else pd.to_datetime(idx.date)
    hours = idx.hour

    entrada_mask = hours == hora_entrada
    salida_mask = hours == hora_salida

    close_entrada = pd.Series(df["close"].values[entrada_mask], index=dates[entrada_mask])
    close_salida = pd.Series(df["close"].values[salida_mask], index=dates[salida_mask])

    close_entrada = close_entrada[~close_entrada.index.duplicated(keep="first")].sort_index()
    close_salida = close_salida[~close_salida.index.duplicated(keep="first")].sort_index()

    # retorno de la sesion diurna (hora_salida -> hora_entrada) del MISMO dia,
    # ya materializado en el momento en que se evalua la entrada
    session_ret = np.log(close_entrada / close_salida.reindex(close_entrada.index))
    return session_ret, dates


def indicators(df, hora_entrada, hora_salida, umbral_caida, ventana_vol):
    session_ret, dates = _session_returns(df, hora_entrada, hora_salida)

    # desviacion tipica de los retornos diurnos de los 'ventana_vol' dias
    # ANTERIORES (shift(1) excluye el propio retorno del dia evaluado)
    vol_ref = session_ret.rolling(window=ventana_vol, min_periods=ventana_vol).std()
    vol_ref = vol_ref.shift(1)

    zscore = session_ret / vol_ref

    out = pd.DataFrame(index=df.index, columns=["session_return", "vol_ref", "zscore"], dtype=float)

    hours = df.index.hour
    entrada_mask = hours == hora_entrada
    entrada_dates = dates[entrada_mask]

    out.loc[entrada_mask, "session_return"] = session_ret.reindex(entrada_dates).values
    out.loc[entrada_mask, "vol_ref"] = vol_ref.reindex(entrada_dates).values
    out.loc[entrada_mask, "zscore"] = zscore.reindex(entrada_dates).values

    return out


def generate_signals(df, hora_entrada, hora_salida, umbral_caida, ventana_vol):
    ind = indicators(df, hora_entrada, hora_salida, umbral_caida, ventana_vol)

    hours = df.index.hour
    weekday = df.index.dayofweek

    entrada_hour_mask = (hours == hora_entrada) & (weekday <= 4)
    salida_hour_mask = hours == hora_salida

    filtro_ok = (ind["zscore"] >= -umbral_caida).fillna(False).values

    entries = pd.Series(entrada_hour_mask & filtro_ok, index=df.index)
    exits = pd.Series(salida_hour_mask, index=df.index)

    return entries, exits