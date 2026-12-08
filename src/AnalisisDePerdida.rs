use crate::GpuCuda::MotorGpuCuda;
use crate::Grafos::{Grafo, PuntoTemporalPerdida};
use crate::Graph6::{CABECERA_GRAPH6, ErrorGraph6, listar_archivos_graph6};
use crate::Neurona::FuncionActivacion;
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::{Duration, Instant};

/// Duración por defecto asignada a cada grafo evaluado (0.2 segundos).
pub const DURACION_ITERACION_DEFECTO: Duration = Duration::from_millis(200);

/// Unidad de trabajo `Send + Sync` que cada hilo decodifica y evalúa localmente.
#[derive(Debug, Clone)]
pub struct TareaGrafo {
    pub origen_archivo: String,
    pub indice_en_archivo: usize,
    pub codigo_g6: String,
}

/// Resultado de pérdida de información en función del tiempo para un grafo evaluado.
#[derive(Debug, Clone)]
pub struct ResultadoPerdida {
    pub origen_archivo: String,
    pub indice_en_archivo: usize,
    pub codigo_g6: String,
    pub num_neuronas: usize,
    pub num_aristas: usize,
    pub pasos_rnn: usize,
    pub ventanas_bptt: usize,
    pub tiempo_ms: f64,
    pub mse_inicial: f64,
    pub mse_final: f64,
    pub mejora_mse: f64,
    pub energia_media_inicial: f64,
    pub energia_media_final: f64,
    pub perdida_energia_media: f64,
    pub curva_temporal: Vec<PuntoTemporalPerdida>,
}

/// Resumen agregado por archivo/familia de grafos en la base de datos.
#[derive(Debug, Clone)]
pub struct ResumenPorArchivo {
    pub archivo: String,
    pub grafos_evaluados: usize,
    pub mse_inicial_promedio: f64,
    pub mse_final_promedio: f64,
    pub mejor_mse_final: f64,
    pub peor_mse_final: f64,
    pub perdida_energia_promedio: f64,
    pub pasos_promedio: f64,
}

/// Motor multihilo de análisis de pérdida de información en función del tiempo
/// sobre listas o bases de datos de grafos en formato `graph6`.
///
/// Cada hilo trabajador decodifica su propio `Grafo<Neurona>` de manera local
/// (evitando contención y respetando `Rc<RefCell<...>>`), ejecuta la propagación
/// RNN durante `duracion_por_iteracion` (0.2 s por defecto) y recolecta las
/// métricas temporales de pérdida.
pub struct AnalisisDePerdida {
    pub duracion_por_iteracion: Duration,
    pub num_hilos: usize,
    pub usar_gpu: bool,
    pub tamano_lote_gpu: usize,
    pub energia_inicial: f64,
    pub objetivo_esperado: f64,
    pub tasa_aprendizaje: f64,
    pub funcion_activacion: FuncionActivacion,
    pub peso_inherente_inicial: f64,
    pub peso_topologico_inicial: f64,
    pub resultados: Vec<ResultadoPerdida>,
    pub errores: Vec<String>,
    pub tiempo_total_analisis: Duration,
    pub motor_usado: String,
}

impl Default for AnalisisDePerdida {
    fn default() -> Self {
        Self::new()
    }
}

impl AnalisisDePerdida {
    /// Crea un analizador configurado con **0.2 s por iteración** y todos los
    /// núcleos de CPU disponibles en el sistema.
    pub fn new() -> Self {
        let hilos_disponibles = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);

        AnalisisDePerdida {
            duracion_por_iteracion: DURACION_ITERACION_DEFECTO,
            num_hilos: hilos_disponibles,
            usar_gpu: true,
            tamano_lote_gpu: 256,
            energia_inicial: 1.0,
            objetivo_esperado: 0.85,
            tasa_aprendizaje: 0.05,
            funcion_activacion: FuncionActivacion::Sigmoide,
            peso_inherente_inicial: 1.0,
            peso_topologico_inicial: 1.0,
            resultados: Vec::new(),
            errores: Vec::new(),
            tiempo_total_analisis: Duration::ZERO,
            motor_usado: String::new(),
        }
    }

    /// Crea un analizador especificando duración por iteración y cantidad de hilos.
    pub fn con_config(duracion_por_iteracion: Duration, num_hilos: usize) -> Self {
        let mut a = Self::new();
        a.duracion_por_iteracion = duracion_por_iteracion;
        a.num_hilos = num_hilos.max(1);
        a
    }

    /// Activa o desactiva la aceleración híbrida por GPU NVIDIA (CUDA/PTX).
    pub fn con_usar_gpu(mut self, usar_gpu: bool) -> Self {
        self.usar_gpu = usar_gpu;
        self
    }

    /// Define cuántos grafos corren simultáneamente en cada oleada de `duracion_por_iteracion` en GPU.
    /// - Menor valor (ej. 24 o 64): más pasos RNN dedicados por grafo, mayor tiempo total.
    /// - Mayor valor (ej. 256 o 512): menor tiempo total, menos pasos dedicados por grafo.
    pub fn con_tamano_lote_gpu(mut self, tamano_lote: usize) -> Self {
        self.tamano_lote_gpu = tamano_lote.max(1);
        self
    }

    /// Permite ajustar los hiperparámetros de la propagación neuronal recurrente.
    pub fn con_hiperparametros(
        mut self,
        energia_inicial: f64,
        objetivo_esperado: f64,
        tasa_aprendizaje: f64,
        funcion_activacion: FuncionActivacion,
    ) -> Self {
        self.energia_inicial = energia_inicial;
        self.objetivo_esperado = objetivo_esperado;
        self.tasa_aprendizaje = tasa_aprendizaje;
        self.funcion_activacion = funcion_activacion;
        self
    }

    /// Analiza en paralelo una lista manual de pares `(etiqueta_origen, codigo_graph6)`.
    pub fn analizar_lista_g6(&mut self, lista: &[(&str, &str)]) -> &[ResultadoPerdida] {
        let tareas: Vec<TareaGrafo> = lista
            .iter()
            .enumerate()
            .map(|(idx, &(origen, codigo))| TareaGrafo {
                origen_archivo: origen.to_string(),
                indice_en_archivo: idx + 1,
                codigo_g6: codigo.to_string(),
            })
            .collect();

        self.ejecutar_en_paralelo(tareas);
        &self.resultados
    }

    /// Analiza en paralelo los grafos de un archivo `.g6`.
    /// Si `limite` es `Some(k)`, evalúa solo los primeros `k` grafos del archivo;
    /// si es `None`, evalúa el archivo completo.
    pub fn analizar_archivo_g6<P: AsRef<Path>>(
        &mut self,
        ruta: P,
        limite: Option<usize>,
    ) -> Result<&[ResultadoPerdida], ErrorGraph6> {
        let tareas = recolectar_tareas_archivo(ruta.as_ref(), None, limite)?;
        self.ejecutar_en_paralelo(tareas);
        Ok(&self.resultados)
    }

    /// Analiza en paralelo todos los archivos `.g6` dentro de un directorio y sus subcarpetas
    /// (por ejemplo `src/base_de_datos`).
    ///
    /// Si `limite_por_archivo` es `Some(k)`, toma hasta `k` grafos por archivo;
    /// si es `None`, procesa la base de datos completa.
    pub fn analizar_directorio_g6<P: AsRef<Path>>(
        &mut self,
        directorio: P,
        limite_por_archivo: Option<usize>,
    ) -> Result<&[ResultadoPerdida], ErrorGraph6> {
        let dir_base = directorio.as_ref();
        let archivos = listar_archivos_graph6(dir_base)?;
        let mut tareas = Vec::new();

        for ruta in archivos {
            let mut del_archivo =
                recolectar_tareas_archivo(&ruta, Some(dir_base), limite_por_archivo)?;
            tareas.append(&mut del_archivo);
        }

        self.ejecutar_en_paralelo(tareas);
        Ok(&self.resultados)
    }

    /// Ejecuta las tareas usando GPU NVIDIA + CPU multihilo (si está habilitada y disponible),
    /// o con reparto dinámico lock-free (`AtomicUsize`) sobre `num_hilos` hilos de CPU.
    fn ejecutar_en_paralelo(&mut self, tareas: Vec<TareaGrafo>) {
        self.resultados.clear();
        self.errores.clear();

        if tareas.is_empty() {
            self.tiempo_total_analisis = Duration::ZERO;
            return;
        }

        let inicio_global = Instant::now();

        if self.usar_gpu {
            match MotorGpuCuda::inicializar() {
                Ok(gpu) => {
                    let nombre_gpu = gpu.nombre_gpu.clone();
                    match gpu.evaluar_lote_hibrido(
                        &tareas,
                        self.num_hilos,
                        self.tamano_lote_gpu,
                        self.duracion_por_iteracion,
                        self.energia_inicial,
                        self.objetivo_esperado,
                        self.tasa_aprendizaje,
                        self.funcion_activacion,
                        self.peso_inherente_inicial,
                        self.peso_topologico_inicial,
                    ) {
                        Ok((mut ok, mut err)) => {
                            self.resultados.append(&mut ok);
                            self.errores.append(&mut err);
                            self.resultados.sort_by(comparar_resultados_perdida);
                            self.tiempo_total_analisis = inicio_global.elapsed();
                            self.motor_usado = format!(
                                "Híbrido CPU ({} hilos) + GPU ({} | lotes de {} grafos)",
                                self.num_hilos, nombre_gpu, self.tamano_lote_gpu
                            );
                            return;
                        }
                        Err(e) => {
                            eprintln!(
                                "[Aviso GPU] Falló ejecución en {} ({}). Usando CPU multihilo.",
                                nombre_gpu, e
                            );
                        }
                    }
                }
                Err(_) => {
                    // Sin GPU NVIDIA accesible: continuamos en CPU multihilo sin fallar
                }
            }
        }

        self.motor_usado = format!("CPU multihilo ({} hilos)", self.num_hilos);
        let total = tareas.len();
        let hilos_efectivos = self.num_hilos.max(1).min(total);
        let siguiente_idx = AtomicUsize::new(0);

        let duracion = self.duracion_por_iteracion;
        let energia_inicial = self.energia_inicial;
        let objetivo_esperado = self.objetivo_esperado;
        let tasa_aprendizaje = self.tasa_aprendizaje;
        let funcion = self.funcion_activacion;
        let peso_inh = self.peso_inherente_inicial;
        let peso_top = self.peso_topologico_inicial;

        let resultados_por_hilo: Vec<(Vec<ResultadoPerdida>, Vec<String>)> =
            thread::scope(|scope| {
                let mut handles = Vec::with_capacity(hilos_efectivos);

                for _ in 0..hilos_efectivos {
                    let tareas_ref = &tareas;
                    let indice_ref = &siguiente_idx;

                    handles.push(scope.spawn(move || {
                        let mut locales_ok = Vec::new();
                        let mut locales_err = Vec::new();

                        loop {
                            let idx = indice_ref.fetch_add(1, Ordering::Relaxed);
                            if idx >= total {
                                break;
                            }

                            let tarea = &tareas_ref[idx];
                            match Grafo::desde_graph6_con_pesos(
                                &tarea.codigo_g6,
                                peso_inh,
                                peso_top,
                            ) {
                                Ok(mut grafo) => {
                                    let num_neuronas = grafo.num_vertices as usize;
                                    let num_aristas = grafo.num_aristas_no_dirigidas();

                                    let metricas = grafo.propagacion_rnn_metricas(
                                        "N0",
                                        energia_inicial,
                                        objetivo_esperado,
                                        tasa_aprendizaje,
                                        funcion,
                                        duracion,
                                    );

                                    locales_ok.push(ResultadoPerdida {
                                        origen_archivo: tarea.origen_archivo.clone(),
                                        indice_en_archivo: tarea.indice_en_archivo,
                                        codigo_g6: tarea.codigo_g6.clone(),
                                        num_neuronas,
                                        num_aristas,
                                        pasos_rnn: metricas.pasos_totales,
                                        ventanas_bptt: metricas.ventanas_bptt,
                                        tiempo_ms: metricas.duracion_real.as_secs_f64() * 1000.0,
                                        mse_inicial: metricas.mse_inicial,
                                        mse_final: metricas.mse_final,
                                        mejora_mse: metricas.mse_inicial - metricas.mse_final,
                                        energia_media_inicial: metricas.energia_media_inicial,
                                        energia_media_final: metricas.energia_media_final,
                                        perdida_energia_media: metricas.perdida_energia_media,
                                        curva_temporal: metricas.curva_temporal,
                                    });
                                }
                                Err(err) => {
                                    locales_err.push(format!(
                                        "{} #{}: {}",
                                        tarea.origen_archivo, tarea.indice_en_archivo, err
                                    ));
                                }
                            }
                        }

                        (locales_ok, locales_err)
                    }));
                }

                handles
                    .into_iter()
                    .map(|h| h.join().expect("Hilo trabajador de AnalisisDePerdida falló"))
                    .collect()
            });

        for (mut ok, mut err) in resultados_por_hilo {
            self.resultados.append(&mut ok);
            self.errores.append(&mut err);
        }

        // Ordenamos de MENOR a MAYOR pérdida de información (MSE final) con desempate determinista
        self.resultados.sort_by(comparar_resultados_perdida);
        self.tiempo_total_analisis = inicio_global.elapsed();
    }

    /// Devuelve los `k` grafos que **menos información perdieron** (menor `mse_final`).
    pub fn top_menor_perdida(&self, k: usize) -> Vec<&ResultadoPerdida> {
        self.resultados.iter().take(k).collect()
    }

    /// Devuelve los `k` grafos que **más información perdieron** (mayor `mse_final`).
    pub fn top_mayor_perdida(&self, k: usize) -> Vec<&ResultadoPerdida> {
        self.resultados.iter().rev().take(k).collect()
    }

    /// Devuelve el mejor grafo (menor `mse_final`) de **cada archivo `.g6`** evaluado.
    /// Ideal para poner a competir la mejor topología de cada familia en una tarea supervisada.
    pub fn mejores_por_archivo(&self) -> Vec<&ResultadoPerdida> {
        let mut vistos: BTreeMap<&str, &ResultadoPerdida> = BTreeMap::new();
        // `self.resultados` ya está ordenado de menor a mayor `mse_final`
        for res in &self.resultados {
            vistos.entry(res.origen_archivo.as_str()).or_insert(res);
        }
        let mut mejores: Vec<&ResultadoPerdida> = vistos.into_values().collect();
        mejores.sort_by(|a, b| comparar_resultados_perdida(a, b));
        mejores
    }

    /// Agrupa los resultados por archivo `.g6` y los ordena de menor a mayor pérdida promedio.
    pub fn resumen_por_archivo(&self) -> Vec<ResumenPorArchivo> {
        let mut grupos: BTreeMap<&str, Vec<&ResultadoPerdida>> = BTreeMap::new();
        for res in &self.resultados {
            grupos
                .entry(res.origen_archivo.as_str())
                .or_default()
                .push(res);
        }

        let mut resumenes: Vec<ResumenPorArchivo> = grupos
            .into_iter()
            .map(|(archivo, items)| {
                let count = items.len() as f64;
                let mse_ini_prom = items.iter().map(|r| r.mse_inicial).sum::<f64>() / count;
                let mse_fin_prom = items.iter().map(|r| r.mse_final).sum::<f64>() / count;
                let mejor = items
                    .iter()
                    .map(|r| r.mse_final)
                    .fold(f64::INFINITY, f64::min);
                let peor = items
                    .iter()
                    .map(|r| r.mse_final)
                    .fold(f64::NEG_INFINITY, f64::max);
                let perdida_e_prom =
                    items.iter().map(|r| r.perdida_energia_media).sum::<f64>() / count;
                let pasos_prom = items.iter().map(|r| r.pasos_rnn as f64).sum::<f64>() / count;

                ResumenPorArchivo {
                    archivo: archivo.to_string(),
                    grafos_evaluados: items.len(),
                    mse_inicial_promedio: mse_ini_prom,
                    mse_final_promedio: mse_fin_prom,
                    mejor_mse_final: mejor,
                    peor_mse_final: peor,
                    perdida_energia_promedio: perdida_e_prom,
                    pasos_promedio: pasos_prom,
                }
            })
            .collect();

        resumenes.sort_by(|a, b| a.mse_final_promedio.total_cmp(&b.mse_final_promedio));
        resumenes
    }

    /// Imprime un reporte completo con el ranking por familia/archivo, los grafos
    /// que menos información perdieron y su evolución temporal durante los 0.2 s.
    pub fn mostrar_reporte(&self, top_k: usize) {
        println!(
            "=== ANÁLISIS DE PÉRDIDA DE INFORMACIÓN ({} | {:.2}s por iteración) ===",
            if self.motor_usado.is_empty() {
                format!("{} hilos", self.num_hilos)
            } else {
                self.motor_usado.clone()
            },
            self.duracion_por_iteracion.as_secs_f64()
        );
        println!(
            "Grafos evaluados: {} | Errores: {} | Tiempo real total: {:.2}s\n",
            self.resultados.len(),
            self.errores.len(),
            self.tiempo_total_analisis.as_secs_f64()
        );

        let por_archivo = self.resumen_por_archivo();
        if por_archivo.len() > 1 {
            println!("--- Ranking por archivo/familia (menor pérdida promedio primero) ---");
            let segs = self.duracion_por_iteracion.as_secs_f64();
            for (pos, r) in por_archivo.iter().enumerate() {
                println!(
                    "{:>2}. {:<20} | N={:<4} | MSE: {:.6} -> {:.6} (mejor: {:.6}) | Pérd.E: {:.4} | Pasos/{:.2}s: {:.0}",
                    pos + 1,
                    r.archivo,
                    r.grafos_evaluados,
                    r.mse_inicial_promedio,
                    r.mse_final_promedio,
                    r.mejor_mse_final,
                    r.perdida_energia_promedio,
                    segs,
                    r.pasos_promedio
                );
            }
            println!();
        }

        println!("--- Top {} grafos con MENOR pérdida de información ---", top_k);
        for (pos, r) in self.top_menor_perdida(top_k).iter().enumerate() {
            let g6_corto = if r.codigo_g6.chars().count() > 18 {
                let pref: String = r.codigo_g6.chars().take(15).collect();
                format!("{}...", pref)
            } else {
                r.codigo_g6.clone()
            };
            println!(
                "{:>2}. {:<18} #{:<4} | g6: {:<18} | V={:<3} E={:<4} | Pasos={:<6} | MSE: {:.6} -> {:.6} (Δ {:+.6}) | E_med: {:.4}",
                pos + 1,
                r.origen_archivo,
                r.indice_en_archivo,
                g6_corto,
                r.num_neuronas,
                r.num_aristas,
                r.pasos_rnn,
                r.mse_inicial,
                r.mse_final,
                -r.mejora_mse,
                r.energia_media_final
            );
            if !r.curva_temporal.is_empty() {
                let puntos: Vec<String> = r
                    .curva_temporal
                    .iter()
                    .map(|p| format!("{:.0}ms:{:.5}", p.tiempo_ms, p.mse))
                    .collect();
                println!("    Curva temporal MSE(t): [{}]", puntos.join(" -> "));
            }
        }

        if self.resultados.len() > top_k {
            println!(
                "\n--- Top {} grafos con MAYOR pérdida de información (contraste) ---",
                top_k.min(3)
            );
            for (pos, r) in self.top_mayor_perdida(top_k.min(3)).iter().enumerate() {
                println!(
                    "{:>2}. {:<18} #{:<4} | V={:<3} E={:<4} | Pasos={:<6} | MSE: {:.6} -> {:.6} | E_med: {:.4}",
                    pos + 1,
                    r.origen_archivo,
                    r.indice_en_archivo,
                    r.num_neuronas,
                    r.num_aristas,
                    r.pasos_rnn,
                    r.mse_inicial,
                    r.mse_final,
                    r.energia_media_final
                );
            }
        }
    }
}

fn recolectar_tareas_archivo(
    ruta: &Path,
    directorio_base: Option<&Path>,
    limite: Option<usize>,
) -> Result<Vec<TareaGrafo>, ErrorGraph6> {
    let nombre = directorio_base
        .and_then(|base| ruta.strip_prefix(base).ok())
        .and_then(|rel| rel.to_str())
        .or_else(|| ruta.file_name().and_then(|n| n.to_str()))
        .unwrap_or("desconocido")
        .to_string();

    let archivo = File::open(ruta).map_err(|e| ErrorGraph6::ErrorIo(e.to_string()))?;
    let lector = BufReader::new(archivo);
    let mut tareas = Vec::new();
    let mut indice_grafo = 0usize;

    for linea_res in lector.lines() {
        let linea_raw = linea_res.map_err(|e| ErrorGraph6::ErrorIo(e.to_string()))?;
        let linea = linea_raw.trim();
        if linea.is_empty() || linea == CABECERA_GRAPH6 {
            continue;
        }

        indice_grafo += 1;
        tareas.push(TareaGrafo {
            origen_archivo: nombre.clone(),
            indice_en_archivo: indice_grafo,
            codigo_g6: linea.to_string(),
        });

        if let Some(max) = limite
            && tareas.len() >= max
        {
            break;
        }
    }

    Ok(tareas)
}

fn comparar_resultados_perdida(a: &ResultadoPerdida, b: &ResultadoPerdida) -> std::cmp::Ordering {
    a.mse_final
        .total_cmp(&b.mse_final)
        .then_with(|| a.perdida_energia_media.total_cmp(&b.perdida_energia_media))
        .then_with(|| b.mejora_mse.total_cmp(&a.mejora_mse))
        .then_with(|| a.origen_archivo.cmp(&b.origen_archivo))
        .then_with(|| a.indice_en_archivo.cmp(&b.indice_en_archivo))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn analisis_paralelo_lista_0_2_segundos() {
        let benchmarks = [
            ("Ciclo_C5", "DqK"),
            ("Completo_K5", "D~{"),
            ("Hipercubo_Q3", "Gr`HOk"),
            ("Petersen", "IheA@GUAo"),
        ];

        // Con 4 hilos en paralelo y 0.2s por grafo, los 4 deben completarse en ~0.2s-0.5s (no 0.8s+)
        let mut analisis = AnalisisDePerdida::con_config(Duration::from_millis(200), 4);
        analisis.analizar_lista_g6(&benchmarks);

        assert_eq!(analisis.resultados.len(), 4);
        assert!(analisis.errores.is_empty());

        // Verificamos que cada iteración respetó los ~0.2s y generó pasos y curva temporal
        for r in &analisis.resultados {
            assert!(r.tiempo_ms >= 190.0);
            assert!(r.pasos_rnn > 0);
            assert!(!r.curva_temporal.is_empty());
            assert!(r.mse_final.is_finite());
        }

        // Verificamos que los resultados estén ordenados de menor a mayor pérdida (mse_final)
        for par in analisis.resultados.windows(2) {
            assert!(par[0].mse_final <= par[1].mse_final);
        }
    }

    #[test]
    fn analisis_paralelo_desde_base_de_datos_g6() {
        let dir = Path::new("src/base_de_datos");
        if !dir.exists() {
            return;
        }

        // Probamos 1 grafo por archivo en paralelo con 0.2s cada uno
        let archivos = listar_archivos_graph6(dir).expect("Listar archivos .g6");
        let mut analisis = AnalisisDePerdida::new();
        analisis
            .analizar_directorio_g6(dir, Some(1))
            .expect("Análisis paralelo de base_de_datos exitoso");

        assert_eq!(analisis.resultados.len(), archivos.len());
        assert!(analisis.errores.is_empty());

        let resumenes = analisis.resumen_por_archivo();
        assert_eq!(resumenes.len(), archivos.len());
        assert!(resumenes[0].mse_final_promedio <= resumenes[resumenes.len() - 1].mse_final_promedio);
    }
}
