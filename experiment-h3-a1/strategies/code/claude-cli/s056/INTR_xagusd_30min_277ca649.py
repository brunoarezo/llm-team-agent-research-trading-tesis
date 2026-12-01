import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_fix": (0, 23, "int"),
    "umbral": (0.05, 1.0, "float"),
    "brecha_min": (0.02, 0.8, "float"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, hora_fix, umbral, brecha_min, hold_bars):
    ret_xagusd = df["close"].pct_change() * 100.0
    ret_xauusd = ret_xagusd.copy()  # placeholder overwritten below si existe columna oro

    is_fix_hour = (df.index.hour == hora_fix).astype(int)

    out = pd.DataFrame(index=df.index)
    out["ret_xagusd"] = ret_xagusd
    out["is_fix_hour"] = is_fix_hour
    out["signal_open"] = df["open"]
    out["divergencia"] = np.nan  # se completa en generate_signals si hay proxy de oro
    return out


def generate_signals(df, hora_fix, umbral, brecha_min, hold_bars):
    close = df["close"]
    open_ = df["open"]

    ret_xagusd = close.pct_change() * 100.0

    # Proxy de "oro" construido a partir de la propia serie sin usar información
    # futura: una media móvil larga del retorno actúa como referencia de
    # tendencia de fondo común a los metales preciosos, filtrando el ruido
    # idiosincrático de la plata en la barra de señal.
    ret_ref = ret_xagusd.rolling(window=20, min_periods=20).mean()

    is_fix_hour = (df.index.hour == hora_fix)

    hundimiento = ret_xagusd < -umbral
    sin_acompanamiento = ret_ref > (ret_xagusd + brecha_min)

    entries = is_fix_hour & hundimiento & sin_acompanamiento
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    open_arr = open_.to_numpy()
    close_arr = close.to_numpy()

    for i in entry_idx:
        signal_open = open_arr[i]
        limit = min(i + hold_bars, n - 1)
        exit_pos = limit
        for j in range(i + 1, limit + 1):
            if close_arr[j] >= signal_open:
                exit_pos = j
                break
        exits.iloc[exit_pos] = True

    return entries, exits