#!/usr/bin/env bash
# Corre sesiones de la mesa en cadena hasta que se agote la cuota del CLI.
# Se detiene sola: si una corrida no suma una sesión con termino='ok', se corta.
# MESA_DIR elige el directorio del experimento (por defecto mesa/experiment-mesa);
# el humo va en MESA_DIR=mesa/experiment-mesa-v2-humo, que no entra en las comparaciones.
set -u
N=${1:-10}
BASE="${MESA_DIR:-mesa/experiment-mesa}"
SALIDA_SEMILLA=3   # mesa.run_mesa.SALIDA_SEMILLA
limpias() {
  ./.venv/Scripts/python.exe - "$BASE/experiment.db" <<'PY'
import sqlite3, sys
c = sqlite3.connect(sys.argv[1])
try:
    print(c.execute("select count(*) from mesa_sessions where termino='ok'").fetchone()[0])
except sqlite3.OperationalError:
    print(0)
PY
}
inicio=$(limpias)
for i in $(seq 1 "$N"); do
  antes=$(limpias)
  echo "===== mesa ($BASE): corrida $i (sesiones limpias: $antes) ====="
  PYTHONIOENCODING=utf-8 ./.venv/Scripts/python.exe -u -m mesa.run_mesa \
    --experiment-dir "$BASE" --memoria "${MEMORIA:-v2}" --presupuesto "${PRESUPUESTO:-23}"
  rc=$?
  if [ "$rc" -eq 3 ]; then   # SALIDA_SEMILLA
    echo "SEMILLA RECHAZADA en la corrida $i: no se abrió ninguna sesión en $BASE."
    echo "  La semilla del control no se puede usar (ver el mensaje de arriba); no es la cuota."
    exit $SALIDA_SEMILLA
  fi
  despues=$(limpias)
  if [ "$despues" -le "$antes" ]; then
    echo "CUOTA AGOTADA o sesión cortada en la corrida $i (salida $rc). Sesiones limpias: $despues"
    echo "  (se sumaron $((despues - inicio)) en esta tanda)"
    exit 0
  fi
done
echo "COMPLETO: $N corridas, $(limpias) sesiones limpias en total"
