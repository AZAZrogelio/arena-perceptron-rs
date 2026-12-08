use crate::AnalisisDePerdida::ResultadoPerdida;
use crate::Graph6::decodificar_graph6;
use crate::PrediccionRelacion::EvaluacionGrafoCupid;
use std::collections::{HashMap, VecDeque};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::{Duration, Instant};

/// Perfil completo estructural, dinámico, físico y computacional de una topología `.g6`.
#[derive(Debug, Clone)]
pub struct PerfilTopologia {
    pub origen_archivo: String,
    pub indice_en_archivo: usize,
    pub codigo_g6: String,

    // --- 1. Propiedades estructurales / teoría de grafos ---
    pub num_neuronas: usize,
    pub num_aristas: usize,
    pub densidad: f64,
    pub grado_medio: f64,
    pub heterogeneidad_grado: f64,
    pub componentes_conexas: usize,
    pub fraccion_gigante: f64,
    /// Primer número de Betti (ciclos independientes): E - V + C. (0 = acíclico, 1 = unicíclico).
    pub ciclos_independientes: usize,
    pub camino_medio: f64,
    pub diametro: usize,
    pub coeficiente_agrupamiento: f64,

    // --- 2. Dinámica física / laboratorio de señales (sin techo lineal) ---
    /// Capacidad de Memoria Temporal (Jaeger Memory Capacity, retardos τ = 1..=10).
    pub capacidad_memoria: f64,
    /// Exactitud en XOR temporal no lineal: XOR(sign(u(t-1)), sign(u(t-2))) en [0, 1].
    pub exactitud_xor_temporal: f64,
    /// Resistencia al sobre-suavizado (diversidad espacial de estados tras difusión, [0, 1]).
    pub indice_no_oversmoothing: f64,
    /// Velocidad de difusión normalizada (inverso de pasos para cubrir 80% de la componente gigante).
    pub velocidad_difusion: f64,
    /// Robustez ante fallo aleatorio del 15% de neuronas (fracción de conectividad/señal sobreviviente).
    pub robustez_fallo: f64,

    // --- 3. Resultados heredados de Fase 1 (Pérdida) y Fase 2 (Cupid) ---
    pub mse_fase_perdida: f64,
    pub exactitud_cupid: f64,
    pub f1_cupid: f64,
    pub tiempo_cupid_s: f64,

    // --- 4. Índices de síntesis y nicho óptimo ---
    /// Eficiencia: rendimiento combinado ponderado por compacidad estructural.
    pub eficiencia_topologica: f64,
    /// Puntaje global compuesto (0..=100) combinando todos los ejes normalizados.
    pub puntaje_global: f64,
    /// Categoría estructural detectada (Acíclico, Unicíclico, Disperso cíclico, Denso, etc.).
    pub tipo_topologia: String,
    /// Aplicación o régimen físico donde esta topología saca su máximo provecho.
    pub mejor_provecho: String,
}

/// Motor de análisis estadístico multidimensional (`estadisticas.rs`) para descubrir
/// el máximo provecho físico, dinámico y computacional de cada topología de grafo.
pub struct Estadisticas {
    pub perfiles: Vec<PerfilTopologia>,
    pub tiempo_calculo: Duration,
}

impl Default for Estadisticas {
    fn default() -> Self {
        Self::new()
    }
}

impl Estadisticas {
    pub fn new() -> Self {
        Estadisticas {
            perfiles: Vec::new(),
            tiempo_calculo: Duration::ZERO,
        }
    }

    /// Evalúa en paralelo todas las topologías candidatas combinando:
    /// - Métricas estructurales de grafos (Betti/ciclos, clustering, diámetro, densidad).
    /// - Pruebas físicas y no lineales (Capacidad de Memoria, XOR temporal, Anti-Oversmoothing,
    ///   Velocidad de Difusión y Robustez ante fallo de neuronas).
    /// - Resultados de la Fase 1 (`AnalisisDePerdida`) y Fase 2 (`PrediccionRelacion`).
    pub fn analizar_topologias(
        resultados_perdida: &[&ResultadoPerdida],
        resultados_cupid: &[EvaluacionGrafoCupid],
        num_hilos: usize,
    ) -> Self {
        let inicio = Instant::now();
        if resultados_perdida.is_empty() {
            return Self::new();
        }

        // Indexamos resultados de Cupid por (archivo, indice) para unirlos limpiamente
        let mut mapa_cupid: HashMap<(&str, usize), &EvaluacionGrafoCupid> = HashMap::new();
        for c in resultados_cupid {
            mapa_cupid.insert((c.origen_archivo.as_str(), c.indice_en_archivo), c);
        }

        let total = resultados_perdida.len();
        let hilos = num_hilos.max(1).min(total);
        let siguiente = AtomicUsize::new(0);

        let perfiles_hilos: Vec<Vec<PerfilTopologia>> = thread::scope(|scope| {
            let mut handles = Vec::with_capacity(hilos);
            for _ in 0..hilos {
                let idx_ref = &siguiente;
                let mapa_ref = &mapa_cupid;
                handles.push(scope.spawn(move || {
                    let mut locales = Vec::new();
                    loop {
                        let i = idx_ref.fetch_add(1, Ordering::Relaxed);
                        if i >= total {
                            break;
                        }
                        let res_p = resultados_perdida[i];
                        let cupid = mapa_ref
                            .get(&(res_p.origen_archivo.as_str(), res_p.indice_en_archivo))
                            .copied();
                        if let Ok(perfil) = evaluar_perfil_topologia(res_p, cupid, (i as u64) + 17)
                        {
                            locales.push(perfil);
                        }
                    }
                    locales
                }));
            }
            handles
                .into_iter()
                .map(|h| h.join().expect("Hilo de Estadisticas falló"))
                .collect()
        });

        let mut perfiles = Vec::with_capacity(total);
        for mut v in perfiles_hilos {
            perfiles.append(&mut v);
        }

        calcular_puntajes_y_nichos(&mut perfiles);
        perfiles.sort_by(|a, b| b.puntaje_global.total_cmp(&a.puntaje_global));

        Estadisticas {
            perfiles,
            tiempo_calculo: inicio.elapsed(),
        }
    }

    /// Imprime el tablero visual completo en consola:
    /// 1. Campeones por categoría (Memoria, XOR No Lineal, Anti-Oversmoothing, Robustez, Difusión, Eficiencia).
    /// 2. Matriz detallada de propiedades físicas y estructurales por archivo `.g6`.
    /// 3. Barras visuales de "Máximo Provecho" por cada topología.
    pub fn mostrar_tablero(&self) {
        if self.perfiles.is_empty() {
            println!("No hay perfiles en Estadisticas para mostrar.");
            return;
        }

        println!(
            "\n=========================================================================================================="
        );
        println!(
            "  LABORATORIO DE ESTADÍSTICAS TOPOLÓGICAS ({} topologías evaluadas en {:.2}s)",
            self.perfiles.len(),
            self.tiempo_calculo.as_secs_f64()
        );
        println!(
            "=========================================================================================================="
        );

        // 1. Podio de especialistas (donde cada topología brilla sin chocar en un solo techo)
        println!("\n--- 🏆 CAMPEONES POR ESPECIALIDAD (MÁXIMO PROVECHO POR EJE) ---");
        if let Some(p) = self
            .perfiles
            .iter()
            .max_by(|a, b| a.capacidad_memoria.total_cmp(&b.capacidad_memoria))
        {
            println!(
                "  🧠 Memoria Temporal (MC)      : {:<22} #{:<4} | MC = {:.2}/10 | V={:<3} E={:<4} ({})",
                p.origen_archivo, p.indice_en_archivo, p.capacidad_memoria, p.num_neuronas, p.num_aristas, p.tipo_topologia
            );
        }
        if let Some(p) = self
            .perfiles
            .iter()
            .max_by(|a, b| a.exactitud_xor_temporal.total_cmp(&b.exactitud_xor_temporal))
        {
            println!(
                "  ⚡ Cómputo No Lineal (XOR-t)  : {:<22} #{:<4} | XOR = {:>5.1}%  | V={:<3} E={:<4} ({})",
                p.origen_archivo,
                p.indice_en_archivo,
                p.exactitud_xor_temporal * 100.0,
                p.num_neuronas,
                p.num_aristas,
                p.tipo_topologia
            );
        }
        if let Some(p) = self
            .perfiles
            .iter()
            .max_by(|a, b| a.indice_no_oversmoothing.total_cmp(&b.indice_no_oversmoothing))
        {
            println!(
                "  🌊 Anti-Oversmoothing (Div.)  : {:<22} #{:<4} | Div = {:>5.1}%  | V={:<3} E={:<4} ({})",
                p.origen_archivo,
                p.indice_en_archivo,
                p.indice_no_oversmoothing * 100.0,
                p.num_neuronas,
                p.num_aristas,
                p.tipo_topologia
            );
        }
        if let Some(p) = self
            .perfiles
            .iter()
            .max_by(|a, b| a.robustez_fallo.total_cmp(&b.robustez_fallo))
        {
            println!(
                "  🛡️  Robustez ante fallos (-15%): {:<22} #{:<4} | Rob = {:>5.1}%  | V={:<3} E={:<4} ({})",
                p.origen_archivo,
                p.indice_en_archivo,
                p.robustez_fallo * 100.0,
                p.num_neuronas,
                p.num_aristas,
                p.tipo_topologia
            );
        }
        if let Some(p) = self
            .perfiles
            .iter()
            .max_by(|a, b| a.velocidad_difusion.total_cmp(&b.velocidad_difusion))
        {
            println!(
                "  🚀 Velocidad de Difusión      : {:<22} #{:<4} | Dif = {:>5.1}%  | Diam={} | Cam={:.2}",
                p.origen_archivo,
                p.indice_en_archivo,
                p.velocidad_difusion * 100.0,
                p.diametro,
                p.camino_medio
            );
        }
        if let Some(p) = self
            .perfiles
            .iter()
            .max_by(|a, b| a.eficiencia_topologica.total_cmp(&b.eficiencia_topologica))
        {
            println!(
                "  ⚙️  Eficiencia (rend./tamaño)  : {:<22} #{:<4} | Efic = {:>5.2}  | V={:<3} E={:<4} ({})",
                p.origen_archivo, p.indice_en_archivo, p.eficiencia_topologica, p.num_neuronas, p.num_aristas, p.tipo_topologia
            );
        }
        if let Some(p) = self.perfiles.first() {
            println!(
                "  ⭐ Global Balanceado          : {:<22} #{:<4} | Score = {:>5.1}/100 | {}",
                p.origen_archivo, p.indice_en_archivo, p.puntaje_global, p.mejor_provecho
            );
        }

        // 2. Tabla numérica comparativa completa (aquí se ve cómo SÍ se separan las topologías)
        println!("\n--- 📊 MATRIZ MULTIDIMENSIONAL DE TOPOLOGÍAS (ordenadas por Puntaje Global) ---");
        println!(
            "{:<3} {:<22} {:>4} {:>4} {:>5} {:>5} {:>6} {:>6} {:>6} {:>6} {:>6} {:>6}  Máximo Provecho",
            "#", "Archivo (.g6)", "V", "E", "β1", "Clus", "Mem", "XOR%", "Div%", "Rob%", "Dif%", "Glob"
        );
        println!("{}", "-".repeat(126));

        for (i, p) in self.perfiles.iter().enumerate() {
            let nombre_corto = truncar_texto(&p.origen_archivo, 22);
            println!(
                "{:>2}. {:<22} {:>4} {:>4} {:>5} {:>5.2} {:>6.2} {:>5.1}% {:>5.1}% {:>5.1}% {:>5.1}% {:>6.1}  {}",
                i + 1,
                nombre_corto,
                p.num_neuronas,
                p.num_aristas,
                p.ciclos_independientes,
                p.coeficiente_agrupamiento,
                p.capacidad_memoria,
                p.exactitud_xor_temporal * 100.0,
                p.indice_no_oversmoothing * 100.0,
                p.robustez_fallo * 100.0,
                p.velocidad_difusion * 100.0,
                p.puntaje_global,
                p.mejor_provecho
            );
        }

        // 3. Visualización rápida con barras ASCII del Top 5 global
        println!("\n--- 📈 PERFIL VISUAL DEL TOP 5 (barras normalizadas 0..100%) ---");
        let max_mc = self
            .perfiles
            .iter()
            .map(|p| p.capacidad_memoria)
            .fold(1e-6_f64, f64::max);

        for (i, p) in self.perfiles.iter().take(5).enumerate() {
            println!(
                "{}. {} #{} [{} | V={}, E={}, β1={}, Diam={}] -> {}",
                i + 1,
                p.origen_archivo,
                p.indice_en_archivo,
                p.tipo_topologia,
                p.num_neuronas,
                p.num_aristas,
                p.ciclos_independientes,
                p.diametro,
                p.mejor_provecho
            );
            println!(
                "   Memoria  {} {:>5.2}  | XOR-NoLin {} {:>5.1}% | Diversidad {} {:>5.1}%",
                barra(p.capacidad_memoria / max_mc),
                p.capacidad_memoria,
                barra(((p.exactitud_xor_temporal - 0.5) * 2.0).clamp(0.0, 1.0)),
                p.exactitud_xor_temporal * 100.0,
                barra(p.indice_no_oversmoothing),
                p.indice_no_oversmoothing * 100.0
            );
            println!(
                "   Robustez {} {:>5.1}% | Difusión  {} {:>5.1}% | Global     {} {:>5.1}/100",
                barra(p.robustez_fallo),
                p.robustez_fallo * 100.0,
                barra(p.velocidad_difusion),
                p.velocidad_difusion * 100.0,
                barra(p.puntaje_global / 100.0),
                p.puntaje_global
            );
        }
    }

    /// Exporta todas las métricas calculadas a un archivo CSV para análisis externo o gráficas.
    pub fn exportar_csv<P: AsRef<Path>>(&self, ruta: P) -> Result<(), String> {
        let archivo = File::create(ruta.as_ref())
            .map_err(|e| format!("No se pudo crear '{}': {}", ruta.as_ref().display(), e))?;
        let mut w = BufWriter::new(archivo);

        writeln!(
            w,
            "archivo,indice,tipo_topologia,neuronas,aristas,densidad,grado_medio,heterogeneidad_grado,componentes,fraccion_gigante,ciclos_betti1,camino_medio,diametro,clustering,capacidad_memoria,xor_temporal_acc,anti_oversmoothing,velocidad_difusion,robustez_fallo,mse_fase1,cupid_acc,cupid_f1,eficiencia_topologica,puntaje_global,mejor_provecho"
        )
        .map_err(|e| e.to_string())?;

        for p in &self.perfiles {
            writeln!(
                w,
                "{},{},{},{},{},{:.6},{:.4},{:.4},{},{:.4},{},{:.4},{},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.6},{:.4},{:.4},{:.4},{:.2},{}",
                escapar_csv(&p.origen_archivo),
                p.indice_en_archivo,
                escapar_csv(&p.tipo_topologia),
                p.num_neuronas,
                p.num_aristas,
                p.densidad,
                p.grado_medio,
                p.heterogeneidad_grado,
                p.componentes_conexas,
                p.fraccion_gigante,
                p.ciclos_independientes,
                p.camino_medio,
                p.diametro,
                p.coeficiente_agrupamiento,
                p.capacidad_memoria,
                p.exactitud_xor_temporal,
                p.indice_no_oversmoothing,
                p.velocidad_difusion,
                p.robustez_fallo,
                p.mse_fase_perdida,
                p.exactitud_cupid,
                p.f1_cupid,
                p.eficiencia_topologica,
                p.puntaje_global,
                escapar_csv(&p.mejor_provecho)
            )
            .map_err(|e| e.to_string())?;
        }

        w.flush().map_err(|e| e.to_string())?;
        Ok(())
    }

    /// Devuelve los `k` perfiles mejor evaluados según `puntaje_global`.
    pub fn top_mejores(&self, k: usize) -> &[PerfilTopologia] {
        let lim = k.min(self.perfiles.len());
        &self.perfiles[..lim]
    }

    /// Devuelve etiquetas de campeonatos/destacados de una topología dentro del tablero estadístico.
    pub fn insignias_topologia(&self, archivo: &str, indice: usize) -> Vec<&'static str> {
        let mut insignias = Vec::new();
        let coincide = |p: &PerfilTopologia| p.origen_archivo == archivo && p.indice_en_archivo == indice;

        if self.perfiles.first().is_some_and(coincide) {
            insignias.push("⭐ #1 Global");
        }
        if self
            .perfiles
            .iter()
            .max_by(|a, b| a.capacidad_memoria.total_cmp(&b.capacidad_memoria))
            .is_some_and(coincide)
        {
            insignias.push("🧠 Top Memoria");
        }
        if self
            .perfiles
            .iter()
            .max_by(|a, b| a.exactitud_xor_temporal.total_cmp(&b.exactitud_xor_temporal))
            .is_some_and(coincide)
        {
            insignias.push("⚡ Top XOR");
        }
        if self
            .perfiles
            .iter()
            .max_by(|a, b| a.indice_no_oversmoothing.total_cmp(&b.indice_no_oversmoothing))
            .is_some_and(coincide)
        {
            insignias.push("🌊 Top Diversidad");
        }
        if self
            .perfiles
            .iter()
            .max_by(|a, b| a.robustez_fallo.total_cmp(&b.robustez_fallo))
            .is_some_and(coincide)
        {
            insignias.push("🛡️ Top Robustez");
        }
        if self
            .perfiles
            .iter()
            .max_by(|a, b| a.velocidad_difusion.total_cmp(&b.velocidad_difusion))
            .is_some_and(coincide)
        {
            insignias.push("🚀 Top Difusión");
        }
        if self
            .perfiles
            .iter()
            .max_by(|a, b| a.eficiencia_topologica.total_cmp(&b.eficiencia_topologica))
            .is_some_and(coincide)
        {
            insignias.push("⚙️ Top Eficiencia");
        }
        if self
            .perfiles
            .iter()
            .max_by(|a, b| {
                a.exactitud_cupid
                    .total_cmp(&b.exactitud_cupid)
                    .then_with(|| a.f1_cupid.total_cmp(&b.f1_cupid))
            })
            .is_some_and(|p| p.exactitud_cupid > 0.0 && coincide(p))
        {
            insignias.push("🏆 #1 Cupid");
        }
        insignias
    }
}

fn evaluar_perfil_topologia(
    res_p: &ResultadoPerdida,
    cupid: Option<&EvaluacionGrafoCupid>,
    semilla: u64,
) -> Result<PerfilTopologia, String> {
    let datos = decodificar_graph6(&res_p.codigo_g6).map_err(|e| e.to_string())?;
    let n = datos.num_vertices;
    if n == 0 {
        return Err("Grafo vacío".to_string());
    }
    let m = datos.aristas.len();

    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for &(u, v) in &datos.aristas {
        adj[u].push(v);
        adj[v].push(u);
    }
    for lista in &mut adj {
        lista.sort_unstable();
    }

    // --- 1. Métricas estructurales ---
    let densidad = if n > 1 {
        (2.0 * m as f64) / (n as f64 * (n - 1) as f64)
    } else {
        0.0
    };
    let grado_medio = (2.0 * m as f64) / n as f64;
    let var_grado = adj
        .iter()
        .map(|vecinos| {
            let d = vecinos.len() as f64 - grado_medio;
            d * d
        })
        .sum::<f64>()
        / n as f64;
    let heterogeneidad_grado = var_grado.sqrt();

    let (componentes_conexas, comp_gigante) = analizar_componentes(&adj);
    let fraccion_gigante = comp_gigante.len() as f64 / n as f64;
    let ciclos_independientes = (m + componentes_conexas).saturating_sub(n);

    let (camino_medio, diametro) = calcular_distancias_geodesicas(&adj, &comp_gigante);
    let coeficiente_agrupamiento = calcular_clustering(&adj);

    // --- 2. Pruebas dinámicas y físicas sobre la topología real ---
    let (capacidad_memoria, exactitud_xor_temporal, indice_no_oversmoothing) =
        evaluar_dinamica_reservorio(&adj, semilla);
    let velocidad_difusion = evaluar_velocidad_difusion(&adj, &comp_gigante);
    let robustez_fallo = evaluar_robustez_fallo(&adj, semilla ^ 0xA5A5_1234);

    let exactitud_cupid = cupid.map(|c| c.exactitud_val).unwrap_or(0.0);
    let f1_cupid = cupid.map(|c| c.f1_val).unwrap_or(0.0);
    let tiempo_cupid_s = cupid
        .map(|c| c.tiempo_entrenamiento.as_secs_f64())
        .unwrap_or(0.0);

    let tipo_topologia = clasificar_tipo_topologia(
        n,
        m,
        densidad,
        componentes_conexas,
        ciclos_independientes,
        heterogeneidad_grado,
    );

    Ok(PerfilTopologia {
        origen_archivo: res_p.origen_archivo.clone(),
        indice_en_archivo: res_p.indice_en_archivo,
        codigo_g6: res_p.codigo_g6.clone(),
        num_neuronas: n,
        num_aristas: m,
        densidad,
        grado_medio,
        heterogeneidad_grado,
        componentes_conexas,
        fraccion_gigante,
        ciclos_independientes,
        camino_medio,
        diametro,
        coeficiente_agrupamiento,
        capacidad_memoria,
        exactitud_xor_temporal,
        indice_no_oversmoothing,
        velocidad_difusion,
        robustez_fallo,
        mse_fase_perdida: res_p.mse_final,
        exactitud_cupid,
        f1_cupid,
        tiempo_cupid_s,
        eficiencia_topologica: 0.0,
        puntaje_global: 0.0,
        tipo_topologia,
        mejor_provecho: String::new(),
    })
}

fn analizar_componentes(adj: &[Vec<usize>]) -> (usize, Vec<usize>) {
    let n = adj.len();
    let mut visitado = vec![false; n];
    let mut num_comp = 0usize;
    let mut gigante: Vec<usize> = Vec::new();
    let mut cola = VecDeque::new();

    for inicio in 0..n {
        if visitado[inicio] {
            continue;
        }
        num_comp += 1;
        let mut actual = Vec::new();
        visitado[inicio] = true;
        cola.push_back(inicio);

        while let Some(u) = cola.pop_front() {
            actual.push(u);
            for &v in &adj[u] {
                if !visitado[v] {
                    visitado[v] = true;
                    cola.push_back(v);
                }
            }
        }
        if actual.len() > gigante.len() {
            gigante = actual;
        }
    }

    (num_comp, gigante)
}

fn calcular_distancias_geodesicas(adj: &[Vec<usize>], gigante: &[usize]) -> (f64, usize) {
    if gigante.len() <= 1 {
        return (0.0, 0);
    }

    let n = adj.len();
    let mut dist = vec![usize::MAX; n];
    let mut cola = VecDeque::new();
    let mut suma_dist = 0usize;
    let mut pares = 0usize;
    let mut diametro = 0usize;

    // Para grafos grandes (V > 64) muestreamos hasta 32 orígenes equiespaciados para mantener O(V+E)
    let paso = (gigante.len() / 32).max(1);
    for &origen in gigante.iter().step_by(paso) {
        dist.fill(usize::MAX);
        dist[origen] = 0;
        cola.push_back(origen);

        while let Some(u) = cola.pop_front() {
            let du = dist[u];
            if du > diametro {
                diametro = du;
            }
            for &v in &adj[u] {
                if dist[v] == usize::MAX {
                    dist[v] = du + 1;
                    suma_dist += du + 1;
                    pares += 1;
                    cola.push_back(v);
                }
            }
        }
    }

    let camino_medio = if pares > 0 {
        suma_dist as f64 / pares as f64
    } else {
        0.0
    };
    (camino_medio, diametro)
}

fn calcular_clustering(adj: &[Vec<usize>]) -> f64 {
    let n = adj.len();
    if n == 0 {
        return 0.0;
    }

    let mut suma = 0.0;
    for vecinos in adj {
        let k = vecinos.len();
        if k < 2 {
            continue;
        }
        let mut triangulos = 0usize;
        for i in 0..k {
            let v1 = vecinos[i];
            for &v2 in &vecinos[(i + 1)..k] {
                if adj[v1].binary_search(&v2).is_ok() {
                    triangulos += 1;
                }
            }
        }
        suma += (2.0 * triangulos as f64) / (k as f64 * (k - 1) as f64);
    }
    suma / n as f64
}

/// Evalúa el grafo como un **Reservorio Dinámico Físico (Graph Echo-State Network)**:
/// 1. **Capacidad de Memoria (MC)**: reconstrucción lineal de `u(t - τ)` para `τ = 1..=10`.
/// 2. **XOR Temporal No Lineal**: clasificación de `XOR(sign(u(t-1)), sign(u(t-2)))` usando
///    términos lineales + cuadráticos del estado topológico.
/// 3. **Anti-Oversmoothing**: diversidad espacial promedio entre neuronas distintas.
fn evaluar_dinamica_reservorio(adj: &[Vec<usize>], semilla: u64) -> (f64, f64, f64) {
    let n = adj.len();
    let total_aristas: usize = adj.iter().map(|v| v.len()).sum();
    if n == 0 || total_aristas == 0 {
        // Sin aristas: no hay acoplamiento ni memoria temporal topológica
        return (0.0, 0.5, 0.0);
    }

    // Estimamos el radio espectral de la matriz de adyacencia normalizada simétrica D^-1/2 A D^-1/2
    // y escalamos la dinámica cerca del borde del caos (rho ≈ 0.92) para que cada topología rinda al máximo
    let inv_sqrt_d: Vec<f64> = adj
        .iter()
        .map(|v| {
            if v.is_empty() {
                0.0
            } else {
                1.0 / (v.len() as f64).sqrt()
            }
        })
        .collect();

    // PRNG determinista
    let mut rng = semilla
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let mut rand_bipolar = || -> f64 {
        rng = rng
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = (rng >> 11) as f64 / ((1u64 << 53) as f64);
        u * 2.0 - 1.0
    };

    // Pesos de inyección de señal y signos alternados en aristas (permiten interferencia constructiva/destructiva)
    let mut w_in = vec![0.0; n];
    // Inyectamos la señal en ~25% de las neuronas (mínimo 1) para obligar a que viaje por el grafo
    let num_entradas = (n / 4).max(1);
    for i in 0..num_entradas {
        let idx = (i * n) / num_entradas;
        w_in[idx] = 0.65 * rand_bipolar();
    }

    // Pesos asimétricos fijos sobre las aristas reales del grafo (física de acoplamiento)
    let mut pesos_adj: Vec<Vec<f64>> = Vec::with_capacity(n);
    for u in 0..n {
        let mut fila = Vec::with_capacity(adj[u].len());
        for &v in &adj[u] {
            let signo = if ((u * 31 + v * 17) ^ (semilla as usize)).is_multiple_of(2) {
                1.0
            } else {
                -1.0
            };
            fila.push(0.92 * signo * inv_sqrt_d[u] * inv_sqrt_d[v]);
        }
        pesos_adj.push(fila);
    }

    const PASOS_WARMUP: usize = 30;
    const PASOS_TRAIN: usize = 200;
    const PASOS_TEST: usize = 100;
    const TOTAL_PASOS: usize = PASOS_WARMUP + PASOS_TRAIN + PASOS_TEST;

    // Secuencia de entrada u(t) en [-1, 1]
    let mut senal_u = Vec::with_capacity(TOTAL_PASOS);
    for _ in 0..TOTAL_PASOS {
        senal_u.push(rand_bipolar());
    }

    // Seleccionamos hasta `d_obs = min(n, 20)` neuronas representativas distribuidas en el grafo
    let d_obs = n.min(20);
    let obs_indices: Vec<usize> = (0..d_obs).map(|i| (i * n) / d_obs).collect();

    let mut h = vec![0.0; n];
    let mut h_next = vec![0.0; n];
    let mut estados_obs: Vec<Vec<f64>> = Vec::with_capacity(PASOS_TRAIN + PASOS_TEST);
    let mut suma_diversidad = 0.0;
    let mut muestras_div = 0usize;

    for (t, &ut) in senal_u.iter().enumerate() {
        for u in 0..n {
            let mut acc = w_in[u] * ut;
            for (k, &v) in adj[u].iter().enumerate() {
                acc += pesos_adj[u][k] * h[v];
            }
            h_next[u] = acc.tanh();
        }
        std::mem::swap(&mut h, &mut h_next);

        if t >= PASOS_WARMUP {
            let mut obs = Vec::with_capacity(d_obs);
            for &idx in &obs_indices {
                obs.push(h[idx]);
            }
            estados_obs.push(obs);

            // Diversidad espacial (anti-oversmoothing): desviación estándar entre neuronas del grafo
            let media = h.iter().sum::<f64>() / n as f64;
            let var = h.iter().map(|&v| (v - media) * (v - media)).sum::<f64>() / n as f64;
            let energia = (h.iter().map(|&v| v * v).sum::<f64>() / n as f64).sqrt();
            if energia > 1e-6 {
                // Razón std / RMS en [0, 1]: 0 si todas las neuronas son idénticas (oversmoothing total)
                suma_diversidad += (var.sqrt() / energia).clamp(0.0, 1.0);
            }
            muestras_div += 1;
        }
    }

    let indice_no_oversmoothing = if muestras_div > 0 {
        suma_diversidad / muestras_div as f64
    } else {
        0.0
    };

    // --- 1. Capacidad de Memoria (retardos τ = 1..=10) vía Ridge Regression ---
    let mut capacidad_memoria = 0.0;
    for tau in 1..=10usize {
        let mut x_train = Vec::with_capacity(PASOS_TRAIN - tau);
        let mut y_train = Vec::with_capacity(PASOS_TRAIN - tau);
        for t in tau..PASOS_TRAIN {
            x_train.push(&estados_obs[t][..]);
            y_train.push(senal_u[PASOS_WARMUP + t - tau]);
        }

        if let Some(pesos_r) = ridge_regression(&x_train, &y_train, 1e-3) {
            let mut y_true = Vec::with_capacity(PASOS_TEST);
            let mut y_pred = Vec::with_capacity(PASOS_TEST);
            for t in PASOS_TRAIN..(PASOS_TRAIN + PASOS_TEST) {
                y_true.push(senal_u[PASOS_WARMUP + t - tau]);
                y_pred.push(evaluar_lineal(&estados_obs[t], &pesos_r));
            }
            let r2 = correlacion_cuadrada(&y_true, &y_pred);
            capacidad_memoria += r2;
        }
    }

    // --- 2. XOR Temporal No Lineal: XOR(u(t-1) > 0, u(t-2) > 0) ---
    // Usamos características [h_i, h_i^2] (el cuadrado captura interacciones no lineales del estado)
    let estados_nolin: Vec<Vec<f64>> = estados_obs
        .iter()
        .map(|obs| {
            let mut v = Vec::with_capacity(obs.len() * 2);
            for &x in obs {
                v.push(x);
                v.push(x * x);
            }
            v
        })
        .collect();

    let mut x_xor_tr = Vec::with_capacity(PASOS_TRAIN - 2);
    let mut y_xor_tr = Vec::with_capacity(PASOS_TRAIN - 2);
    for t in 2..PASOS_TRAIN {
        let b1 = senal_u[PASOS_WARMUP + t - 1] >= 0.0;
        let b2 = senal_u[PASOS_WARMUP + t - 2] >= 0.0;
        x_xor_tr.push(&estados_nolin[t][..]);
        y_xor_tr.push(if b1 ^ b2 { 1.0 } else { -1.0 });
    }

    let exactitud_xor_temporal = if let Some(w_xor) = ridge_regression(&x_xor_tr, &y_xor_tr, 1e-2) {
        let mut aciertos = 0usize;
        for t in PASOS_TRAIN..(PASOS_TRAIN + PASOS_TEST) {
            let b1 = senal_u[PASOS_WARMUP + t - 1] >= 0.0;
            let b2 = senal_u[PASOS_WARMUP + t - 2] >= 0.0;
            let pred = evaluar_lineal(&estados_nolin[t], &w_xor) >= 0.0;
            if pred == (b1 ^ b2) {
                aciertos += 1;
            }
        }
        aciertos as f64 / PASOS_TEST as f64
    } else {
        0.5
    };

    (
        capacidad_memoria,
        exactitud_xor_temporal,
        indice_no_oversmoothing,
    )
}

/// Mide qué tan rápido un pulso desde el nodo más conectado cubre el 80% de la componente gigante.
fn evaluar_velocidad_difusion(adj: &[Vec<usize>], gigante: &[usize]) -> f64 {
    let n = adj.len();
    if gigante.len() <= 1 {
        return 0.0;
    }

    let origen = *gigante
        .iter()
        .max_by_key(|&&u| adj[u].len())
        .unwrap_or(&gigante[0]);

    let meta = ((gigante.len() as f64) * 0.80).ceil() as usize;
    let mut visitado = vec![false; n];
    let mut cola = VecDeque::new();
    visitado[origen] = true;
    cola.push_back((origen, 0usize));

    let mut cubiertos = 0usize;
    let mut pasos_80 = gigante.len();

    while let Some((u, d)) = cola.pop_front() {
        cubiertos += 1;
        if cubiertos >= meta {
            pasos_80 = d;
            break;
        }
        for &v in &adj[u] {
            if !visitado[v] {
                visitado[v] = true;
                cola.push_back((v, d + 1));
            }
        }
    }

    // Normalizado en [0, 1] considerando la fracción del grafo que sí pertenece a la componente gigante
    let fraccion_alcance = gigante.len() as f64 / n as f64;
    let rapidez = 1.0 / (1.0 + (pasos_80 as f64) * 0.35);
    (rapidez * fraccion_alcance).clamp(0.0, 1.0)
}

/// Elimina 15% de neuronas en 5 ensayos aleatorios y mide qué fracción de la componente gigante sobrevive.
fn evaluar_robustez_fallo(adj: &[Vec<usize>], semilla: u64) -> f64 {
    let n = adj.len();
    if n <= 2 {
        return 0.0;
    }

    let (_, gigante_base) = analizar_componentes(adj);
    if gigante_base.len() <= 1 {
        return 0.0;
    }

    let num_caidos = ((n as f64) * 0.15).ceil() as usize;
    let sobrevivientes_teoricos = n.saturating_sub(num_caidos).max(1);
    let mut rng = semilla
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);

    const ENSAYOS: usize = 5;
    let mut suma_ratio = 0.0;

    for _ in 0..ENSAYOS {
        let mut orden: Vec<usize> = (0..n).collect();
        for i in 0..num_caidos.min(n) {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let j = i + ((rng >> 32) as usize % (n - i));
            orden.swap(i, j);
        }

        let mut caido = vec![false; n];
        for &idx in orden.iter().take(num_caidos.min(n)) {
            caido[idx] = true;
        }

        // Mayor componente conexa entre los nodos vivos
        let mut vis = vec![false; n];
        let mut max_comp = 0usize;
        let mut cola = VecDeque::new();
        for u in 0..n {
            if caido[u] || vis[u] {
                continue;
            }
            let mut tam = 0usize;
            vis[u] = true;
            cola.push_back(u);
            while let Some(curr) = cola.pop_front() {
                tam += 1;
                for &v in &adj[curr] {
                    if !caido[v] && !vis[v] {
                        vis[v] = true;
                        cola.push_back(v);
                    }
                }
            }
            max_comp = max_comp.max(tam);
        }

        suma_ratio += (max_comp as f64 / sobrevivientes_teoricos as f64).clamp(0.0, 1.0);
    }

    suma_ratio / ENSAYOS as f64
}

fn clasificar_tipo_topologia(
    n: usize,
    m: usize,
    densidad: f64,
    componentes: usize,
    ciclos_betti1: usize,
    heterogeneidad: f64,
) -> String {
    if m == 0 {
        "Sin aristas (aislado)".to_string()
    } else if ciclos_betti1 == 0 {
        if componentes == 1 {
            "Árbol acíclico".to_string()
        } else {
            "Bosque acíclico".to_string()
        }
    } else if ciclos_betti1 == 1 {
        "Unicíclico (anillo/ciclo)".to_string()
    } else if densidad >= 0.35 {
        "Denso altamente conectado".to_string()
    } else if heterogeneidad < 0.05 {
        format!("Regular (k≈{:.0})", (2.0 * m as f64) / n as f64)
    } else {
        "Disperso cíclico".to_string()
    }
}

fn calcular_puntajes_y_nichos(perfiles: &mut [PerfilTopologia]) {
    if perfiles.is_empty() {
        return;
    }

    let max_mc = perfiles
        .iter()
        .map(|p| p.capacidad_memoria)
        .fold(1e-6_f64, f64::max);

    for p in perfiles.iter_mut() {
        let s_mem = (p.capacidad_memoria / max_mc).clamp(0.0, 1.0);
        let s_xor = ((p.exactitud_xor_temporal - 0.50) * 2.0).clamp(0.0, 1.0);
        let s_div = p.indice_no_oversmoothing.clamp(0.0, 1.0);
        let s_rob = p.robustez_fallo.clamp(0.0, 1.0);
        let s_dif = p.velocidad_difusion.clamp(0.0, 1.0);
        let s_cupid = ((p.exactitud_cupid - 0.50) * 2.0).clamp(0.0, 1.0);

        // Eficiencia: calidad dinámica + aprendizaje (pesos suman 1.0) dividida por costo logarítmico
        let costo = ((p.num_neuronas + p.num_aristas) as f64 + 2.0).log2();
        p.eficiencia_topologica =
            (10.0 * (0.30 * s_mem + 0.30 * s_xor + 0.20 * s_div + 0.20 * s_cupid)) / costo;

        // Puntaje global balanceado (0..100) ponderando todos los ejes físicos y computacionales
        p.puntaje_global = 100.0
            * (0.25 * s_mem
                + 0.25 * s_xor
                + 0.15 * s_div
                + 0.15 * s_rob
                + 0.10 * s_dif
                + 0.10 * s_cupid);
    }

    let max_efic = perfiles
        .iter()
        .map(|p| p.eficiencia_topologica)
        .fold(1e-6_f64, f64::max);

    for p in perfiles.iter_mut() {
        let ejes = [
            (
                (p.capacidad_memoria / max_mc).clamp(0.0, 1.0),
                "Memoria temporal / Reservorio",
            ),
            (
                ((p.exactitud_xor_temporal - 0.50) * 2.0).clamp(0.0, 1.0),
                "Cómputo no lineal (XOR temporal)",
            ),
            (
                p.indice_no_oversmoothing,
                "Representación diversa (anti-oversmoothing)",
            ),
            (p.robustez_fallo, "Tolerancia a fallos / Redundancia"),
            (p.velocidad_difusion, "Difusión rápida de señales"),
            (
                (p.eficiencia_topologica / max_efic).clamp(0.0, 1.0),
                "Alta eficiencia compacta",
            ),
        ];

        let mejor = ejes
            .iter()
            .max_by(|a, b| a.0.total_cmp(&b.0))
            .map(|(_, nombre)| *nombre)
            .unwrap_or("Propósito general");

        p.mejor_provecho = if p.num_aristas == 0 {
            "Sin acoplamiento (control base)".to_string()
        } else {
            mejor.to_string()
        };
    }
}

/// Resuelve Ridge Regression `(X^T X + lambda I) w = X^T y` con término de sesgo incluido.
fn ridge_regression(x: &[&[f64]], y: &[f64], lambda: f64) -> Option<Vec<f64>> {
    if x.is_empty() || x.len() != y.len() {
        return None;
    }
    let d = x[0].len();
    let p = d + 1; // +1 para el intercepto (sesgo)

    let mut a = vec![vec![0.0; p + 1]; p];
    for (xi, &yi) in x.iter().zip(y.iter()) {
        for r in 0..d {
            let xr = xi[r];
            for c in r..d {
                a[r][c] += xr * xi[c];
            }
            a[r][d] += xr;
            a[r][p] += xr * yi;
        }
        a[d][d] += 1.0;
        a[d][p] += yi;
    }

    for r in 0..p {
        for c in 0..r {
            a[r][c] = a[c][r];
        }
        a[r][r] += lambda;
    }

    // Eliminación de Gauss-Jordan con pivoteo parcial
    for col in 0..p {
        let mut pivote = col;
        let mut max_val = a[col][col].abs();
        for (r, fila) in a.iter().enumerate().take(p).skip(col + 1) {
            let val = fila[col].abs();
            if val > max_val {
                max_val = val;
                pivote = r;
            }
        }
        if max_val < 1e-12 {
            return None;
        }
        a.swap(col, pivote);

        let diag = a[col][col];
        for val in a[col].iter_mut().take(p + 1).skip(col) {
            *val /= diag;
        }

        for r in 0..p {
            if r == col {
                continue;
            }
            let factor = a[r][col];
            if factor.abs() > 1e-15 {
                for c in col..=p {
                    a[r][c] -= factor * a[col][c];
                }
            }
        }
    }

    Some((0..p).map(|r| a[r][p]).collect())
}

fn evaluar_lineal(x: &[f64], w: &[f64]) -> f64 {
    let mut suma = w[x.len()];
    for (&xi, &wi) in x.iter().zip(w.iter()) {
        suma += xi * wi;
    }
    suma
}

fn correlacion_cuadrada(y_true: &[f64], y_pred: &[f64]) -> f64 {
    if y_true.len() < 2 || y_true.len() != y_pred.len() {
        return 0.0;
    }
    let n = y_true.len() as f64;
    let mt = y_true.iter().sum::<f64>() / n;
    let mp = y_pred.iter().sum::<f64>() / n;
    let mut num = 0.0;
    let mut dt = 0.0;
    let mut dp = 0.0;
    for (&t, &p) in y_true.iter().zip(y_pred.iter()) {
        let a = t - mt;
        let b = p - mp;
        num += a * b;
        dt += a * a;
        dp += b * b;
    }
    let den = dt * dp;
    if den > 1e-12 {
        ((num * num) / den).clamp(0.0, 1.0)
    } else {
        0.0
    }
}

fn barra(fraccion: f64) -> String {
    let llenos = (fraccion.clamp(0.0, 1.0) * 10.0).round() as usize;
    format!("{}{}", "█".repeat(llenos), "░".repeat(10 - llenos))
}

fn truncar_texto(texto: &str, max_chars: usize) -> String {
    let total = texto.chars().count();
    if total > max_chars && max_chars >= 2 {
        let prefijo: String = texto.chars().take(max_chars - 2).collect();
        format!("{}..", prefijo)
    } else {
        texto.to_string()
    }
}

fn escapar_csv(valor: &str) -> String {
    format!("\"{}\"", valor.replace('"', "\"\""))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy(archivo: &str, idx: usize, g6: &str) -> ResultadoPerdida {
        ResultadoPerdida {
            origen_archivo: archivo.to_string(),
            indice_en_archivo: idx,
            codigo_g6: g6.to_string(),
            num_neuronas: 0,
            num_aristas: 0,
            pasos_rnn: 0,
            ventanas_bptt: 0,
            tiempo_ms: 0.0,
            mse_inicial: 0.0,
            mse_final: 0.0,
            mejora_mse: 0.0,
            energia_media_inicial: 0.0,
            energia_media_final: 0.0,
            perdida_energia_media: 0.0,
            curva_temporal: Vec::new(),
        }
    }

    #[test]
    fn estadisticas_separa_topologias_sin_techo() {
        let petersen = dummy("Petersen.g6", 1, "IheA@GUAo"); // 10 vértices, 15 aristas, β1=6
        let k5 = dummy("CompletoK5.g6", 1, "D~{"); // 5 vértices, 10 aristas, clustering=1.0
        let aislado = dummy("SinAristas.g6", 1, "D??"); // 5 vértices, 0 aristas

        let lista = [&petersen, &k5, &aislado];
        let stats = Estadisticas::analizar_topologias(&lista, &[], 4);

        assert_eq!(stats.perfiles.len(), 3);

        let p_pet = stats
            .perfiles
            .iter()
            .find(|p| p.origen_archivo == "Petersen.g6")
            .unwrap();
        let p_k5 = stats
            .perfiles
            .iter()
            .find(|p| p.origen_archivo == "CompletoK5.g6")
            .unwrap();
        let p_ais = stats
            .perfiles
            .iter()
            .find(|p| p.origen_archivo == "SinAristas.g6")
            .unwrap();

        // Propiedades exactas de teoría de grafos
        assert_eq!(p_pet.ciclos_independientes, 6);
        assert_eq!(p_pet.diametro, 2);
        assert!((p_k5.coeficiente_agrupamiento - 1.0).abs() < 1e-9);
        assert_eq!(p_ais.capacidad_memoria, 0.0);

        // Petersen debe superar claramente al grafo aislado en memoria y puntaje global
        assert!(p_pet.capacidad_memoria > p_ais.capacidad_memoria);
        assert!(p_pet.puntaje_global > p_ais.puntaje_global + 20.0);
    }

    #[test]
    fn exportar_csv_escapa_nombres_con_comas() {
        let con_coma = dummy("G_4K<6AK<0,5V150_.g6", 4, "IheA@GUAo");
        let lista = [&con_coma];
        let stats = Estadisticas::analizar_topologias(&lista, &[], 1);

        let ruta = std::env::temp_dir().join("test_estadisticas_comas.csv");
        stats.exportar_csv(&ruta).expect("Exportar CSV válido");
        let contenido = std::fs::read_to_string(&ruta).expect("Leer CSV");
        let _ = std::fs::remove_file(&ruta);

        let mut lineas = contenido.lines();
        let cabecera = lineas.next().unwrap();
        let fila = lineas.next().unwrap();
        assert!(fila.starts_with("\"G_4K<6AK<0,5V150_.g6\",4,"));
        // Contamos campos respetando comillas para verificar que cabecera y fila coinciden exactamente
        let contar_campos = |s: &str| -> usize {
            let mut en_comillas = false;
            let mut campos = 1usize;
            for ch in s.chars() {
                match ch {
                    '"' => en_comillas = !en_comillas,
                    ',' if !en_comillas => campos += 1,
                    _ => {}
                }
            }
            campos
        };
        assert_eq!(contar_campos(cabecera), contar_campos(fila));
    }
}
