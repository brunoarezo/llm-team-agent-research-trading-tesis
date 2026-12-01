//+------------------------------------------------------------------+
//| PAIR_eurusd-gbpusd_2h_56ab03bc.mq5                               |
//| Reversion del residuo EURUSD/GBPUSD con filtro de compresion.    |
//|                                                                  |
//| ESTE NO TIENE MAQUINA DE ESTADOS, Y ES A PROPOSITO               |
//|   Los otros cinco pares llevan un bucle con `posicion`. Este es   |
//|   VECTORIAL: emite las cuatro series crudas y deja que el motor   |
//|   decida. Por eso el EA no lleva estado propio y se apoya en el   |
//|   del arnes.                                                      |
//|                                                                   |
//|   Son 3.496 entradas largas y 2.817 cortas sobre 25.615 barras:   |
//|   la inmensa mayoria caen estando ya dentro y el motor las        |
//|   ignora. El arnes hace lo mismo —`AbrirSpread` devuelve falso    |
//|   si ya hay posicion en esa direccion— y el giro directo cierra   |
//|   sin abrir, que es `OppositeEntryMode.Close`.                     |
//|                                                                   |
//| min_periods NO ES LA VENTANA: LAS PRIMERAS SON PARCIALES         |
//|   `rolling(235, min_periods=max(2, 235//3)=78)`. Desde la barra   |
//|   77 ya hay valor, calculado con las barras que HAYA —78, 79,     |
//|   ...— y no con 235. Lo mismo en la ventana corta, con            |
//|   min_periods = max(2, 19//2) = 9.                                 |
//|                                                                   |
//|   Exigir la ventana entera perderia 157 barras de señal al        |
//|   principio; usar siempre 235 barras cuando no las hay daria      |
//|   otro numero. Por eso el EA recorta la ventana a lo disponible   |
//|   con `Bars()` y solo se planta si no llega al minimo.             |
//|                                                                   |
//| LA EXCLUSIVIDAD DEL FINAL DEL FUENTE                              |
//|   `salidas = interior & ~entrada_larga & ~entrada_corta`: en una  |
//|   barra que ademas entra, la salida se CANCELA. No es que se      |
//|   ejecute primero una y luego otra.                                |
//|                                                                   |
//| `std()` sin argumento es ddof=1, en las dos ventanas.             |
//+------------------------------------------------------------------+
#property strict

#include <TesisArnesPar.mqh>

input int      InpZWin      = 235;                  // z_win
input int      InpDispWin   = 19;                   // disp_win
input double   InpEntryZ    = 1.4321365328732372;   // entry_z
input double   InpExitZ     = 0.373205418453117;    // exit_z
input double   InpDispMax   = 0.5234640143632472;   // disp_max
input string   InpSimboloB  = "GBPUSD_TESIS_2H";
input string   InpSalida    = "trades_mt5.csv";
input datetime InpDesde     = D'2018.01.01';
input datetime InpHasta     = D'2026.05.09';

CTesisArnesPar arnes;

int OnInit()
  {
   arnes.Inicio(_Symbol, InpSimboloB, InpDesde, InpHasta, InpSalida);
   return(INIT_SUCCEEDED);
  }

void OnDeinit(const int reason) { arnes.Fin(); }

//+------------------------------------------------------------------+
//| Residuos de las `cuantos` barras que terminan en la barra 1.     |
//| r[cuantos-1] es la barra que decide.                              |
//+------------------------------------------------------------------+
bool Residuos(const int cuantos, double &r[])
  {
   ArrayResize(r, cuantos);
   for(int k = 0; k < cuantos; k++)
     {
      int desp = cuantos - k;
      double ca = iClose(_Symbol, _Period, desp);
      if(ca <= 0.0)
         return(false);
      double cb = 0.0;
      if(!arnes.CierreDeB(iTime(_Symbol, _Period, desp), cb))
         return(false);
      r[k] = MathLog(ca) - MathLog(cb);
     }
   return(true);
  }

//--- Desviacion tipica ddof=1 de las ultimas `n` posiciones de r.
double DesvCola(const double &r[], const int n)
  {
   int total = ArraySize(r);
   double suma = 0.0;
   for(int k = total - n; k < total; k++)
      suma += r[k];
   double media = suma / n;
   double sc = 0.0;
   for(int k = total - n; k < total; k++)
      sc += (r[k] - media) * (r[k] - media);
   return(MathSqrt(sc / (n - 1)));
}

//+------------------------------------------------------------------+
void OnTick()
  {
   if(!arnes.BarraNueva() || !arnes.EnVentana())
      return;

   //--- Barras cerradas disponibles. La 0 se esta formando.
   int disponibles = Bars(_Symbol, _Period) - 1;
   int largo = (int)MathMin(InpZWin, disponibles);
   int min_p = (int)MathMax(2, InpZWin / 3);
   int min_ps = (int)MathMax(2, InpDispWin / 2);
   if(largo < min_p)
      return;

   double r[];
   if(!Residuos(largo, r))
      return;

   double suma = 0.0;
   for(int k = 0; k < largo; k++)
      suma += r[k];
   double media = suma / largo;
   double sc = 0.0;
   for(int k = 0; k < largo; k++)
      sc += (r[k] - media) * (r[k] - media);
   double desviacion = MathSqrt(sc / (largo - 1));
   if(desviacion <= 0.0)
      return;

   int corto = (int)MathMin(InpDispWin, largo);
   if(corto < min_ps)
      return;
   double desv_corta = DesvCola(r, corto);

   double z = (r[largo - 1] - media) / desviacion;
   double ratio = desv_corta / desviacion;

   bool comprimido = (ratio < InpDispMax);
   bool barato = comprimido && (z < -InpEntryZ);
   bool caro   = comprimido && (z >  InpEntryZ);
   bool interior = (MathAbs(z) < InpExitZ);
   //--- La salida CEDE ante cualquier entrada en la misma barra.
   bool salida = interior && !barato && !caro;

   if(salida)
      arnes.Cerrar();
   if(barato)
      arnes.AbrirSpread(true);
   if(caro)
      arnes.AbrirSpread(false);
  }
//+------------------------------------------------------------------+
