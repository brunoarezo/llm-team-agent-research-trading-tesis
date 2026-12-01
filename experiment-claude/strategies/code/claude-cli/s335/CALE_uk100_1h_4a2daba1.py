import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (12, 18, "int"),
    "umbral_caida": (0.5, 2.5, "float"),
    "hold_bars": (4, 10, "int"),
}


def _tuesday_open_return(df):
    # Retorno acumulado del martes desde su primera barra hasta la barra
    # actual (todas cerradas), usando solo información pasada de ese mismo día.
    idx = df.index
    is_tuesday = idx.dayofweek == 1
    day_key = idx.normalize()

    day_open = pd.Series(np.where(is_tuesday, df["open"].values, np.nan), index=idx)
    day_open_df = pd.DataFrame({"key": day_key, "open": day_open})
    first_open_per_day = day_open_df.groupby("key")["open"].transform("first")

    ret = (df["close"] - first_open_per_day) / first_open_per_day
    ret = ret.where(is_tuesday)
    return ret


def _tuesday_running_low(df):
    # Mínimo acumulado del martes hasta la barra actual (incluida), sin
    # usar información futura.
    idx = df.index
    is_tuesday = idx.dayofweek == 1
    day_key = idx.normalize()

    low_masked = pd.Series(np.where(is_tuesday, df["low"].values, np.nan), index=idx)
    tmp = pd.DataFrame({"key": day_key, "low": low_masked})
    running_min = tmp.groupby("key")["low"].cummin()
    running_min = running_min.where(is_tuesday)
    return running_min


def indicators(df, hora_entrada, umbral_caida, hold_bars):
    idx = df.index

    tuesday_ret = _tuesday_open_return(df)
    tuesday_running_low = _tuesday_running_low(df)

    is_tuesday = pd.Series(idx.dayofweek == 1, index=idx)
    is_entry_hour = pd.Series(idx.hour == int(hora_entrada), index=idx)

    out = pd.DataFrame(index=idx)
    out["tuesday_cum_return_pct"] = tuesday_ret * 100.0
    out["tuesday_running_low"] = tuesday_running_low
    out["is_tuesday"] = is_tuesday.astype(float)
    out["is_entry_hour"] = is_entry_hour.astype(float)
    out["umbral_caida_pct"] = -float(umbral_caida)
    out["hold_bars"] = float(hold_bars)
    return out


def generate_signals(df, hora_entrada, umbral_caida, hold_bars):
    idx = df.index
    n = len(df)

    tuesday_ret = _tuesday_open_return(df)
    tuesday_running_low = _tuesday_running_low(df)

    is_tuesday = idx.dayofweek == 1
    is_entry_hour = idx.hour == int(hora_entrada)

    no_crash = tuesday_ret > (-float(umbral_caida) / 100.0)

    entry_mask = is_tuesday & is_entry_hour & no_crash.fillna(False).values
    entries = pd.Series(entry_mask, index=idx)

    exits = pd.Series(False, index=idx)

    entry_positions = np.flatnonzero(entries.values)
    low_values = tuesday_running_low.values
    close_values = df["close"].values
    hb = int(hold_bars)

    for pos in entry_positions:
        tuesday_low_at_entry = low_values[pos]

        # Salida programada: hold_bars barras después de la entrada.
        scheduled_exit_pos = pos + hb
        if scheduled_exit_pos < n:
            exits.iloc[scheduled_exit_pos] = True

        # Salida anticipada: primer cierre por debajo del mínimo del martes
        # registrado antes/hasta la entrada, dentro de la ventana de tenencia.
        end_pos = min(pos + hb, n - 1)
        if not np.isnan(tuesday_low_at_entry):
            for p in range(pos + 1, end_pos + 1):
                if close_values[p] < tuesday_low_at_entry:
                    exits.iloc[p] = True
                    break

    return entries, exits