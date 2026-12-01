import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_pre": (2, 6, "int"),       # barras horarias previas a la fijación usadas para medir el desplazamiento
    "n_atr": (5, 30, "int"),      # periodo del ATR horario usado para normalizar el desplazamiento
    "k": (0.3, 3.0, "float"),     # umbral de extensión (en múltiplos de ATR) para disparar la entrada
    "exit_hour": (18, 23, "int"), # hora GMT de cierre forzoso (fin de sesión americana líquida)
}

# Hora GMT de cierre de la barra de la fijación de Londres. Es la definición
# estructural del evento que se explota (no un parámetro libre): moverla no
# ajustaría la estrategia, cambiaría el fenómeno que se está tradeando.
FIX_HOUR = 16


def indicators(df, n_pre, n_atr, k, exit_hour):
    """
    Calcula los valores continuos intermedios usados por la estrategia:
      - atr: ATR horario de n_atr periodos (True Range promediado, causal).
      - close_ref: close de n_pre barras atrás (nivel de referencia pre-fijación).
      - ext: desplazamiento de la barra de fijación respecto a close_ref,
             normalizado por el ATR. ext < 0 implica caída anómala del
             dólar-canadiense en la ventana previa a la fijación.
    Todos los valores en la barra i usan solo información disponible al
    cierre de la barra i (o anteriores).
    """
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean()

    close_ref = close.shift(n_pre)

    atr_safe = atr.where(atr > 0)
    ext = (close - close_ref) / atr_safe

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["close_ref"] = close_ref
    out["ext"] = ext
    out["hour"] = df.index.hour
    return out


def generate_signals(df, n_pre, n_atr, k, exit_hour):
    """
    Entrada LARGA al cierre de la barra de la fijación (hora == FIX_HOUR)
    cuando la extensión normalizada por ATR de la ventana previa es menor
    que -k (venta anómala que se espera revierta).

    Salida cuando el precio recupera el nivel close_ref registrado en el
    momento de la entrada (reversión completa del desplazamiento) o al
    cierre de la barra de exit_hour (fin de sesión americana líquida),
    lo que ocurra antes. La lógica es path-dependent (depende de qué
    condición se cumple primero barra a barra), por lo que se recorre la
    serie en orden temporal sin usar ninguna barra futura: en cada paso
    solo se leen valores ya calculados en barras iguales o anteriores.
    """
    ind = indicators(df, n_pre, n_atr, k, exit_hour)
    close = df["close"]
    hour = ind["hour"].to_numpy()
    ext = ind["ext"].to_numpy()
    close_ref = ind["close_ref"].to_numpy()
    close_vals = close.to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    level = np.nan

    for i in range(n):
        if not in_position:
            if (
                hour[i] == FIX_HOUR
                and not np.isnan(ext[i])
                and ext[i] < -k
            ):
                entries[i] = True
                in_position = True
                level = close_ref[i]
        else:
            recovered = close_vals[i] >= level
            session_end = hour[i] == exit_hour
            if recovered or session_end:
                exits[i] = True
                in_position = False
                level = np.nan

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits