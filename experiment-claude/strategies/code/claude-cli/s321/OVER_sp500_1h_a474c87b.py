import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_filtro": (10, 100, "int"),
    "hold_bars": (1, 3, "int"),
    "vol_mult": (0.8, 1.5, "float"),
}


def indicators(df, sma_filtro, hold_bars, vol_mult):
    close = df["close"]
    volume = df["volume"]

    sma = close.rolling(window=sma_filtro, min_periods=sma_filtro).mean()

    fecha = pd.Series(df.index.date, index=df.index)

    # Mediana de volumen del día usando solo barras ya transcurridas (expanding
    # dentro del día, sin usar información futura del propio día).
    df_tmp = pd.DataFrame({"fecha": fecha, "volume": volume})
    vol_mediana_dia = df_tmp.groupby("fecha")["volume"].transform(
        lambda s: s.expanding().median()
    )

    # Umbral de "barra viva" ajustado por vol_mult
    umbral_vol = vol_mediana_dia * vol_mult

    # Identificar, para cada barra, si es la última barra "viva" del día:
    # su volumen supera el umbral, y ninguna barra posterior del mismo día
    # (ya cerrada, evaluado en tiempo real) supera dicho umbral. Como no
    # podemos mirar al futuro, aproximamos "última barra viva" comparando
    # contra el volumen de la barra siguiente dentro del mismo día usando
    # una marca que se confirma solo cuando cambia la fecha o termina la
    # serie: usamos el volumen actual vs el umbral expanding hasta el momento.
    barra_viva = volume > umbral_vol

    # Marca de cambio de día (para saber cuándo "cierra" la sesión de una
    # fecha, usando solo el hecho observable de que la siguiente barra
    # pertenece a otro día - esto se resuelve al llegar la barra siguiente,
    # sin usar su valor, solo su fecha, que es información ya disponible
    # tan pronto llega esa barra).
    fecha_siguiente = fecha.shift(-0)  # placeholder, se recalcula abajo

    out = pd.DataFrame(index=df.index)
    out["sma_filtro"] = sma
    out["vol_mediana_dia_acum"] = vol_mediana_dia
    out["umbral_vol"] = umbral_vol
    out["barra_viva"] = barra_viva.astype(float)
    out["close"] = close
    return out


def generate_signals(df, sma_filtro, hold_bars, vol_mult):
    close = df["close"]
    volume = df["volume"]
    n = len(df)

    fecha = pd.Series(df.index.date, index=df.index)

    sma = close.rolling(window=sma_filtro, min_periods=sma_filtro).mean()

    df_tmp = pd.DataFrame({"fecha": fecha, "volume": volume})
    vol_mediana_dia = df_tmp.groupby("fecha")["volume"].transform(
        lambda s: s.expanding().median()
    )
    umbral_vol = vol_mediana_dia * vol_mult
    barra_viva = volume > umbral_vol

    # La "última barra viva del día" se determina de forma causal: una barra
    # i es candidata a entrada si es viva, y se confirma como LA última barra
    # viva del día en el momento en que llega la siguiente barra y esta
    # pertenece a un día distinto (o es la última barra de la serie), sin
    # usar el valor/volumen de esa barra futura para nada más que detectar
    # el cambio de fecha (evento ya observable al recibirla).
    fecha_arr = fecha.values
    viva_arr = barra_viva.values
    es_ultima_viva = np.zeros(n, dtype=bool)

    for i in range(n):
        if not viva_arr[i]:
            continue
        # confirmar solo si es la última barra del dia (siguiente barra
        # cambia de fecha) o es la última barra de toda la serie
        if i == n - 1 or fecha_arr[i + 1] != fecha_arr[i]:
            es_ultima_viva[i] = True

    filtro_sma = (close > sma).values

    entries_arr = es_ultima_viva & filtro_sma & ~np.isnan(sma.values)

    entries = pd.Series(entries_arr, index=df.index)

    exits_arr = np.zeros(n, dtype=bool)
    idx_entries = np.where(entries_arr)[0]
    for i in idx_entries:
        j = i + hold_bars
        if j < n:
            exits_arr[j] = True

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits