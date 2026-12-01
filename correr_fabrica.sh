#!/usr/bin/env bash
# Corre sesiones de la fabrica en cadena hasta que se agote la cuota del CLI.
#
# SE DETIENE SOLA
#   Cuando la cuota se agota, una sesion devuelve 0 ideas en segundos. Sin este
#   guardia el bucle quema las iteraciones restantes en minutos y deja filas
#   vacias que hay que limpiar despues (decisions/0080). Se compara el numero de
#   sesiones limpias antes y despues: si no subio, se corta.
set -u
N=${1:-50}
BASE=experiment-claude/experiment.db
limpias() {
  ./.venv/Scripts/python.exe - "$BASE" <<'PY'
import sqlite3, sys
c = sqlite3.connect(sys.argv[1]); c.row_factory = sqlite3.Row
n = 0
for r in c.execute("select session_num, n_ideas_generated, dropped_at_coder,"
                   " dropped_at_optimizer, dropped_at_gates from sessions"):
    ideas = r[1] or 0
    proc = (r[2] or 0) + (r[3] or 0) + (r[4] or 0)
    apr = c.execute("select count(*) from strategies where session_num=?"
                    " and status='ACTIVE'", (r[0],)).fetchone()[0]
    if ideas > 0 and ideas - proc - apr <= 2:
        n += 1
print(n)
PY
}
inicio=$(limpias)
for i in $(seq 1 "$N"); do
  antes=$(limpias)
  echo "===== fabrica: corrida $i (sesiones limpias: $antes) ====="
  PYTHONIOENCODING=utf-8 ./.venv/Scripts/python.exe -u run_piloto_claude.py
  despues=$(limpias)
  if [ "$despues" -le "$antes" ]; then
    echo "CUOTA AGOTADA en la corrida $i. Sesiones limpias: $despues"
    echo "  (se sumaron $((despues - inicio)) en esta tanda)"
    exit 0
  fi
done
echo "COMPLETO: $N corridas, $(limpias) sesiones limpias en total"
