import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_ini": (18, 22, "int"),
    "hora_fin": (0, 4, "int"),
    "disp_umbral": (0.3, 2.0, "float"),
    "hold_bars": (2, 12, "int"),
    "vol_window": (50, 150, "int"),
}


def _tramo_fino_stats(df, hora_ini, hora_fin):
    """
    Para cada barra del df, calcula d = (close_ultima_tramo / close_primera_tramo) - 1
    del tramo de baja liquidez [hora_ini, hora_fin) que ya está COMPLETAMENTE
    cerrado antes de la barra actual. El valor se publica únicamente en la
    primera barra posterior al cierre del tramo (hora == hora_fin), y en el
    resto de barras es NaN (no se propaga hacia adelante para evitar señales
    fuera de la ventana de disparo).
    """
    horas = df.index.hour

    if hora_ini > hora_fin:
        # el tramo cruza la medianoche, ej. 18 -> 3
        en_tramo = (horas >= hora_ini) | (horas < hora_fin)
    else:
        en_tramo = (horas >= hora_ini) & (horas < hora_fin)

    close = df["close"].values
    n = len(df)

    d = np.full(n, np.nan)
    max_tramo = np.full(n, np.nan)

    first_close = np.nan
    last_close = np.nan
    tramo_max = -np.inf
    tramo_activo = False

    for i in range(n):
        if en_tramo[i]:
            if not tramo_activo:
                # arranca un nuevo tramo
                first_close = close[i]
                tramo_max = df["high"].values[i]
                tramo_activo = True
            else:
                if df["high"].values[i] > tramo_max:
                    tramo_max = df["high"].values[i]
            last_close = close[i]
        else:
            if tramo_activo:
                # el tramo acaba de cerrarse en la barra anterior;
                # esta es la primera barra fuera del tramo -> se publica el resultado
                if first_close != 0 and not np.isnan(first_close):
                    d[i] = (last_close / first_close) - 1.0
                    max_tramo[i] = tramo_max
                tramo_activo = False
                first_close = np.nan
                last_close = np.nan
                tramo_max = -np.inf
            # si no hay tramo activo, no hay nada que publicar

    return pd.Series(d, index=df.index), pd.Series(max_tramo, index=df.index)


def indicators(df, hora_ini, hora_fin, disp_umbral, hold_bars, vol_window):
    hora_ini = int(hora_ini)
    hora_fin = int(hora_fin)
    hold_bars = int(hold_bars)
    vol_window = int(vol_window)

    d, max_tramo = _tramo_fino_stats(df, hora_ini, hora_fin)

    ret = df["close"].pct_change()
    vol = ret.rolling(vol_window, min_periods=max(10, vol_window // 3)).std()
    vol = vol.shift(1)  # solo volatilidad conocida hasta la barra anterior

    umbral_nivel = -disp_umbral * vol

    out = pd.DataFrame(index=df.index)
    out["desplazamiento_tramo"] = d
    out["max_tramo_fino"] = max_tramo
    out["vol_referencia"] = vol
    out["umbral_disparo"] = umbral_nivel
    out["disparo_valido"] = d < umbral_nivel

    return out


def generate_signals(df, hora_ini, hora_fin, disp_umbral, hold_bars, vol_window):
    hora_ini = int(hora_ini)
    hora_fin = int(hora_fin)
    hold_bars = int(hold_bars)
    vol_window = int(vol_window)

    ind = indicators(df, hora_ini, hora_fin, disp_umbral, hold_bars, vol_window)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    disparo = ind["disparo_valido"].fillna(False).values
    max_tramo = ind["max_tramo_fino"].values
    close = df["close"].values
    high = df["high"].values

    en_posicion = False
    barra_entrada = -1
    max_tramo_activo = np.nan

    for i in range(n):
        if not en_posicion and disparo[i]:
            entries.iloc[i] = True
            en_posicion = True
            barra_entrada = i
            max_tramo_activo = max_tramo[i]
            continue

        if en_posicion:
            barras_transcurridas = i - barra_entrada
            salida_por_tiempo = barras_transcurridas >= hold_bars
            salida_por_max = (not np.isnan(max_tramo_activo)) and (close[i] > max_tramo_activo)

            if salida_por_tiempo or salida_por_max:
                exits.iloc[i] = True
                en_posicion = False
                barra_entrada = -1
                max_tramo_activo = np.nan

    return entries, exits