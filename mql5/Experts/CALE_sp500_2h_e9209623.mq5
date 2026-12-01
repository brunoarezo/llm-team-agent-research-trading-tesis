//+------------------------------------------------------------------+
//| CALE_sp500_2h_e9209623.mq5                                       |
//| Compra del cierre semanal del viernes en el S&P con salida el    |
//| lunes (prima de fin de semana).                                  |
//|                                                                  |
//| "PRIMERA BARRA DEL DIA" ES LA PRIMERA CANDIDATA DE UNA RACHA     |
//|   `candidata = dow == d & hour >= hora`, y es primera si la      |
//|   barra anterior no era candidata o era de otro dia natural.     |
//|   Es la primera barra de ese dia de la semana con hora >= hora,  |
//|   con >= y no ==: si falta la barra exacta, vale la siguiente.   |
//|   La primera barra del archivo (sin anterior) cuenta como        |
//|   primera.                                                       |
//|                                                                  |
//| EL RETORNO DE LA SEMANA ES UN pct_change DE 73 BARRAS            |
//|   `close.pct_change(lookback_semana)`: barras, no dias. Es un    |
//|   suelo: `ret_semana >= ret_min`, con >=.                        |
//|                                                                  |
//| LA MAQUINA DE ESTADOS ES if / else                               |
//|   En la barra de salida no se evalua la entrada. La salida es la |
//|   primera barra del lunes con hora >= hora_salida (siempre       |
//|   posterior a la entrada) o `barras_en_posicion >= max_barras`.  |
//|                                                                  |
//| ENTRADA Y SALIDA EN LA MISMA BARRA: 0 VECES (segun el .md).      |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnes.mqh>

input int      InpHoraEntrada    = 14;                    // hora_entrada
input int      InpHoraSalida     = 4;                     // hora_salida
input double   InpRetMin         = 0.013315335334969204;  // ret_min
input int      InpLookbackSemana = 73;                    // lookback_semana
input int      InpMaxBarras      = 18;                    // max_barras
input string   InpSalida = "trades_mt5.csv";
input datetime InpDesde  = D'2018.01.01';
input datetime InpHasta  = D'2026.05.09';

CTesisArnes arnes;

bool dentro = false;
int  barras = 0;

int OnInit()  { arnes.Inicio(_Symbol, InpDesde, InpHasta, InpSalida); return(INIT_SUCCEEDED); }
void OnDeinit(const int reason) { arnes.Fin(); }

int DowDe(const int desp)
  {
   MqlDateTime st;
   TimeToStruct(iTime(_Symbol, _Period, desp), st);
   return((st.day_of_week + 6) % 7);   // lunes 0, como pandas
  }

int HoraDe(const int desp)
  {
   MqlDateTime st;
   TimeToStruct(iTime(_Symbol, _Period, desp), st);
   return(st.hour);
  }

long DiaDe(const int desp)
  {
   return((long)iTime(_Symbol, _Period, desp) / 86400);
  }

bool Candidata(const int desp, const int dow, const int hora)
  {
   return(DowDe(desp) == dow && HoraDe(desp) >= hora);
  }

//+------------------------------------------------------------------+
//| `_primera_barra_del_dia`: candidata cuya anterior no lo era, o    |
//| lo era pero de otro dia natural.                                  |
//+------------------------------------------------------------------+
bool PrimeraDelDia(const int desp, const int dow, const int hora)
  {
   if(!Candidata(desp, dow, hora)) return(false);
   if(iTime(_Symbol, _Period, desp + 1) == 0) return(true);   // clave_prev = -2
   if(!Candidata(desp + 1, dow, hora)) return(true);           // clave_prev = -1
   return(DiaDe(desp + 1) != DiaDe(desp));
  }

void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   double c1 = iClose(_Symbol, _Period, 1);
   if(c1 <= 0.0)
      return;

   bool entrada = false, salida = false;

   if(!dentro)
     {
      if(PrimeraDelDia(1, 4, InpHoraEntrada))
        {
         double c_n = iClose(_Symbol, _Period, 1 + InpLookbackSemana);
         if(c_n > 0.0)
           {
            double ret = c1 / c_n - 1.0;
            if(ret >= InpRetMin)
              { entrada = true; dentro = true; barras = 0; }
           }
        }
     }
   else
     {
      barras++;
      bool por_lunes   = PrimeraDelDia(1, 0, InpHoraSalida);
      bool por_forzosa = barras >= InpMaxBarras;
      if(por_lunes || por_forzosa)
        { salida = true; dentro = false; barras = 0; }
     }

   //--- Conflicto: 0 barras. La guarda queda por regla.
   if(!(salida && entrada))
     {
      if(arnes.Abierto() && salida)
         arnes.Cerrar();
      if(!arnes.Abierto() && entrada)
         arnes.AbrirLargo();
     }
  }
//+------------------------------------------------------------------+
