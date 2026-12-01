import pandas as pd
import numpy as np

PARAM_SPACE = {
    "w_vol": (10, 80, "int"),
    "q_vol": (0.5, 0.95, "float"),
    "hold": (3, 15, "int"),
}


def indicators(df, w_vol, q_vol, hold):
    close = df["close"]

    # Retornos cierre a cierre
    ret = close.pct_change()

    # sigma(t): desviacion tipica de los retornos de las w_vol barras t-w_vol+1..t
    sigma = ret.rolling(window=w_vol, min_periods=w_vol).std()

    # Q(t): cuantil q_vol de las 500 observaciones anteriores a t (sigma(t-500)..sigma(t-1)),
    # excluyendo sigma(t). Se calcula desplazando sigma una posicion y aplicando rolling
    # sobre las 500 previas, sin incluir el valor actual.
    sigma_shift = sigma.shift(1)
    q_level = sigma_shift.rolling(window=500, min_periods=500).quantile(q_vol)

    # Banda de reversion: media y desviacion de los cierres de las 20 barras t-19..t
    mean20 = close.rolling(window=20, min_periods=20).mean()
    std20 = close.rolling(window=20, min_periods=20).std()
    lower_band = mean20 - 1.0 * std20

    out = pd.DataFrame(index=df.index)
    out["sigma"] = sigma
    out["q_level"] = q_level
    out["mean20"] = mean20
    out["std20"] = std20
    out["lower_band"] = lower_band
    out["close"] = close
    out["hold"] = hold
    return out


def generate_signals(df, w_vol, q_vol, hold):
    close = df["close"]
    ind = indicators(df, w_vol, q_vol, hold)

    sigma = ind["sigma"]
    q_level = ind["q_level"]
    lower_band = ind["lower_band"]

    # No operar en la barra de 00:00 (ni como decision ni como ejecucion directa)
    is_midnight = pd.Series(df.index).dt.hour.eq(0).values
    is_midnight = pd.Series(is_midnight, index=df.index)
    operable = ~is_midnight

    # (1) EJE: sigma(t) >= Q(t)
    cond_eje = sigma >= q_level

    # (2) CONSTANTE: cierre por debajo de la banda inferior (mean20 - 1*std20)
    cond_descuento = close < lower_band

    # (3) CONSTANTE: cierre descendente respecto a la barra anterior
    cond_bajando = close < close.shift(1)

    valid = sigma.notna() & q_level.notna() & lower_band.notna() & close.shift(1).notna()

    raw_signal = cond_eje & cond_descuento & cond_bajando & valid

    # La senal se evalua en barra operable; si la barra de decision fuese 00:00 no puede
    # ser barra de decision -> se anula la senal en esas barras.
    raw_signal = raw_signal & operable

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = None
    hold_i = int(hold)

    idx_positions = np.arange(n)
    operable_arr = operable.values
    raw_arr = raw_signal.values

    i = 0
    while i < n:
        if not in_position:
            if raw_arr[i]:
                # entrar en la apertura de la barra operable siguiente
                j = i + 1
                while j < n and not operable_arr[j]:
                    j += 1
                if j < n:
                    entries.iloc[j] = True
                    in_position = True
                    entry_idx = j
                    i = j
                    continue
        else:
            # Salida por tenencia fija: hold barras desde entry_idx, ejecutada
            # en la apertura de la barra inmediatamente posterior al vencimiento.
            vencimiento = entry_idx + hold_i
            exit_exec = vencimiento + 1
            if i == exit_exec:
                k = i
                while k < n and not operable_arr[k]:
                    k += 1
                if k < n:
                    exits.iloc[k] = True
                    in_position = False
                    entry_idx = None
                    i = k
                    continue
                else:
                    # no hay barra operable posterior en la serie; cerrar al final
                    exits.iloc[n - 1] = True
                    in_position = False
                    entry_idx = None
        i += 1

    # Si quedo posicion abierta sin salida emitida, forzar cierre en la ultima barra
    if in_position:
        exits.iloc[n - 1] = True

    return entries, exits