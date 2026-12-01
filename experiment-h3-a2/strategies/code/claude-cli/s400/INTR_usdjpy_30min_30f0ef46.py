import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre_asia": (4, 10, "int"),
    "hora_entrada": (6, 12, "int"),
    "umbral_ret": (0.3, 2.0, "float"),
    "hold_bars": (2, 14, "int"),
    "obj_mult": (0.5, 2.5, "float"),
}


def _asia_session_return(df, hora_cierre_asia):
    # Hora de apertura de la sesion asiatica (fija), y retorno acumulado
    # desde esa apertura hasta la barra de hora == hora_cierre_asia,
    # usando solo datos ya cerrados (shift(1) sobre close).
    hora_apertura_asia = 0
    horas = df.index.hour

    close_prev = df["close"].shift(1)
    log_ret = np.log(df["close"] / close_prev)
    log_ret = log_ret.fillna(0.0)

    fecha = df.index.date
    es_apertura = horas == hora_apertura_asia
    es_cierre_asia = horas == hora_cierre_asia

    # Acumulador de retorno intradia desde la ultima apertura asiatica vista
    grupo_id = pd.Series(np.where(es_apertura, 1, 0), index=df.index).cumsum()
    acumulado = log_ret.groupby(grupo_id).cumsum()

    # Retorno de sesion asiatica solo valido en la barra de cierre asiatico
    ret_sesion_asia = acumulado.where(es_cierre_asia)
    # Propagar el ultimo valor conocido (ya cerrado) hacia adelante
    ret_sesion_asia_cerrado = ret_sesion_asia.ffill().shift(1)

    return ret_sesion_asia_cerrado


def indicators(df, hora_cierre_asia, hora_entrada, umbral_ret, hold_bars, obj_mult):
    out = pd.DataFrame(index=df.index)

    ret_sesion_asia = _asia_session_return(df, hora_cierre_asia)
    out["ret_sesion_asia_cerrado"] = ret_sesion_asia

    # Desviacion tipica de los retornos de sesion asiatica de las ultimas
    # vol_n sesiones (usamos un numero de observaciones fijo moderado,
    # tomado solo sobre valores ya materializados en la barra de cierre asia)
    vol_n = 20
    horas = df.index.hour
    es_cierre_asia = horas == hora_cierre_asia
    valores_cierre = ret_sesion_asia.where(es_cierre_asia).ffill()
    std_sesion_asia = valores_cierre.shift(1).rolling(vol_n, min_periods=5).std()
    out["std_sesion_asia"] = std_sesion_asia

    # Retornos de 30min para el objetivo de salida
    close_prev = df["close"].shift(1)
    ret_30min = np.log(df["close"] / close_prev)
    out["ret_30min"] = ret_30min
    std_30min = ret_30min.shift(1).rolling(vol_n * 10, min_periods=20).std()
    out["std_30min"] = std_30min

    out["umbral_dinamico"] = umbral_ret * std_sesion_asia

    return out


def generate_signals(df, hora_cierre_asia, hora_entrada, umbral_ret, hold_bars, obj_mult):
    ind = indicators(df, hora_cierre_asia, hora_entrada, umbral_ret, hold_bars, obj_mult)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    horas = df.index.hour
    es_entrada_hora = horas == hora_entrada

    ret_sesion_asia = ind["ret_sesion_asia_cerrado"]
    umbral_din = ind["umbral_dinamico"]
    std_30min = ind["std_30min"]

    condicion_entrada = (
        es_entrada_hora
        & ret_sesion_asia.notna()
        & umbral_din.notna()
        & (ret_sesion_asia < 0)
        & (ret_sesion_asia.abs() > umbral_din)
    )

    close = df["close"].values
    idx = df.index

    in_position = False
    entry_idx = -1
    entry_price = 0.0

    cond_arr = condicion_entrada.values
    std30_arr = std_30min.values

    for i in range(n):
        if in_position:
            barras_transcurridas = i - entry_idx
            objetivo = obj_mult * std30_arr[entry_idx] if not np.isnan(std30_arr[entry_idx]) else np.nan
            ret_desde_entrada = np.log(close[i] / entry_price) if entry_price > 0 else 0.0

            salir = False
            if barras_transcurridas >= hold_bars:
                salir = True
            elif not np.isnan(objetivo) and ret_desde_entrada >= objetivo:
                salir = True

            if salir:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_price = 0.0
            continue

        if cond_arr[i]:
            entries.iloc[i] = True
            in_position = True
            entry_idx = i
            entry_price = close[i]

    return entries, exits