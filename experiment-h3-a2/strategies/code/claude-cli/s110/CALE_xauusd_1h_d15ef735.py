import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (14, 22, "int"),
    "umbral_debilidad": (-0.01, 0.005, "float"),
    "hold_bars": (1, 12, "int"),
    "take_atr": (0.5, 4.0, "float"),
    "ventana_atr": (5, 30, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def _retorno_viernes(df):
    close = df["close"]
    dow = pd.Series(df.index.dayofweek, index=df.index)
    fecha = df.index.normalize()
    # Apertura del dia: causal, el primer 'open' del dia ya ocurrio antes
    # que cualquier barra posterior del mismo dia.
    apertura_dia = df.groupby(fecha)["open"].transform("first")
    retorno = (close - apertura_dia) / apertura_dia
    return retorno.where(dow == 4)


def indicators(df, hora_entrada, umbral_debilidad, hold_bars, take_atr, ventana_atr):
    dow = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    retorno_viernes = _retorno_viernes(df)
    atr = _true_range(df).rolling(window=ventana_atr, min_periods=ventana_atr).mean()
    es_hora_objetivo = ((dow == 4) & (hour == hora_entrada)).astype(float)

    out = pd.DataFrame(
        {
            "retorno_viernes": retorno_viernes,
            "atr": atr,
            "es_hora_objetivo_viernes": es_hora_objetivo,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_entrada, umbral_debilidad, hold_bars, take_atr, ventana_atr):
    close = df["close"]
    dow = df.index.dayofweek.to_numpy()
    hour = df.index.hour.to_numpy()

    retorno_viernes = _retorno_viernes(df)
    atr = _true_range(df).rolling(window=ventana_atr, min_periods=ventana_atr).mean()

    candidato_entrada = (
        (dow == 4)
        & (hour == hora_entrada)
        & (retorno_viernes.to_numpy() <= umbral_debilidad)
        & atr.notna().to_numpy()
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.to_numpy()
    atr_vals = atr.to_numpy()

    pos_libre_desde = 0  # evita abrir una nueva entrada mientras hay una posicion abierta
    idx_candidatos = np.where(candidato_entrada)[0]

    for pos in idx_candidatos:
        if pos < pos_libre_desde:
            continue

        # Primera barra de reapertura: el primer lunes posterior a esta barra
        reopen_pos = None
        for j in range(pos + 1, n):
            if dow[j] == 0:
                reopen_pos = j
                break
        if reopen_pos is None:
            continue  # no hay reapertura de lunes disponible en los datos restantes

        salida_por_tiempo = min(reopen_pos + hold_bars, n - 1)

        precio_entrada = close_vals[pos]
        atr_entrada = atr_vals[pos]
        salida_pos = salida_por_tiempo

        if np.isfinite(atr_entrada) and atr_entrada > 0:
            limite_precio = precio_entrada + take_atr * atr_entrada
            for k in range(reopen_pos, salida_por_tiempo + 1):
                if close_vals[k] >= limite_precio:
                    salida_pos = k
                    break

        entries.iloc[pos] = True
        exits.iloc[salida_pos] = True
        pos_libre_desde = salida_pos + 1

    return entries, exits