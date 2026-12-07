use crate::AnalisisDePerdida::ResultadoPerdida;
use crate::Graph6::decodificar_graph6;
use std::fs::File;
use std::io::{self, BufRead, BufReader, Write};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::{Duration, Instant};

/// Nombres legibles de las 14 características emparejadas extraídas de `cupid_algorithm_dataset.csv`.
pub const NOMBRES_CARACTERISTICAS: [&str; 14] = [
    "Diferencia de edad",
    "Diferencia de nivel educativo",
    "Misma ubicación (Urbana/Suburbana/Rural)",
    "Distancia de entorno (Rural-Suburbano-Urbano)",
    "Mismo campo profesional",
    "Mismo lenguaje del amor",
    "Diferencia de ambición profesional",
    "Diferencia de apertura a experiencias",
    "Diferencia de extraversión",
    "Diferencia de amabilidad",
    "Diferencia de responsabilidad",
    "Diferencia de cronotipo (madrugador/nocturno)",
    "Diferencia de espontaneidad",
    "Diferencia de expresividad emocional",
];

const NUM_CARACTERISTICAS: usize = 14;

/// Perfil individual de una persona dentro de la pareja (mismo esquema que Cupid Algorithm).
#[derive(Debug, Clone)]
pub struct PerfilPersona {
    pub edad: f64,
    pub educacion: u8,
    pub ubicacion: String,
    pub campo_carrera: String,
    pub ambicion_carrera: f64,
    pub apertura: f64,
    pub extraversion: f64,
    pub amabilidad: f64,
    pub responsabilidad: f64,
    pub cronotipo: f64,
    pub espontaneidad: f64,
    pub lenguaje_amor: String,
    pub expresividad_emocional: f64,
}

/// Par de personas a evaluar para predecir si la relación va por buen camino.
#[derive(Debug, Clone)]
pub struct ParejaCupid {
    pub persona_a: PerfilPersona,
    pub persona_b: PerfilPersona,
}

impl ParejaCupid {
    /// Transforma ambos perfiles en el vector normalizado de 14 características de afinidad/diferencia.
    pub fn a_vector_caracteristicas(&self) -> Vec<f64> {
        let a = &self.persona_a;
        let b = &self.persona_b;

        let diff_edad = ((a.edad - b.edad).abs() / 37.0).clamp(0.0, 1.5);
        let diff_edu = ((a.educacion as f64 - b.educacion as f64).abs() / 4.0).clamp(0.0, 1.0);
        let misma_ubicacion = if a.ubicacion.eq_ignore_ascii_case(&b.ubicacion) {
            1.0
        } else {
            0.0
        };
        let dist_ubicacion = (valor_ubicacion(&a.ubicacion) - valor_ubicacion(&b.ubicacion)).abs();
        let misma_carrera = if a.campo_carrera.eq_ignore_ascii_case(&b.campo_carrera) {
            1.0
        } else {
            0.0
        };
        let mismo_lenguaje = if a.lenguaje_amor.eq_ignore_ascii_case(&b.lenguaje_amor) {
            1.0
        } else {
            0.0
        };

        vec![
            diff_edad,
            diff_edu,
            misma_ubicacion,
            dist_ubicacion,
            misma_carrera,
            mismo_lenguaje,
            (a.ambicion_carrera - b.ambicion_carrera).abs(),
            (a.apertura - b.apertura).abs(),
            (a.extraversion - b.extraversion).abs(),
            (a.amabilidad - b.amabilidad).abs(),
            (a.responsabilidad - b.responsabilidad).abs(),
            (a.cronotipo - b.cronotipo).abs(),
            (a.espontaneidad - b.espontaneidad).abs(),
            (a.expresividad_emocional - b.expresividad_emocional).abs(),
        ]
    }
}

/// Fila preprocesada lista para entrenamiento o validación.
#[derive(Debug, Clone)]
pub struct MuestraCupid {
    pub caracteristicas: [f64; NUM_CARACTERISTICAS],
    pub compatible: f64,
}

/// Red Neuronal Topológica real construida sobre la estructura exacta (vértices y aristas)
/// de un grafo `.g6`.
///
/// Flujo hacia adelante:
/// 1. Proyección de entrada: cada neurona `u` del grafo recibe las 14 características de la pareja.
/// 2. Paso de mensajes topológicos (`pasos_propagacion` rondas): cada neurona agrega las señales
///    de sus vecinos reales en el grafo ponderadas por los pesos de sus aristas + su `peso_inherente`.
/// 3. Lectura final (`Sigmoide`): combina el estado de todas las neuronas del grafo para emitir
///    la probabilidad de compatibilidad en `[0, 1]`.
///
/// Entrenamiento: retropropagación completa (end-to-end) con entropía cruzada binaria a través
/// de las rondas de propagación del grafo.
#[derive(Debug, Clone)]
pub struct RedGrafoNeuronal {
    pub num_neuronas: usize,
    pub num_aristas_no_dirigidas: usize,
    pub pasos_propagacion: usize,
    row_ptr: Vec<usize>,
    src_idx: Vec<usize>,
    norm_grado: Vec<f64>,
    w_in: Vec<f64>,
    b_in: Vec<f64>,
    w_aristas: Vec<f64>,
    peso_inherente: Vec<f64>,
    b_prop: Vec<f64>,
    w_out: Vec<f64>,
    b_out: f64,
}

impl RedGrafoNeuronal {
    /// Construye una red neuronal topológica a partir de un código `graph6`.
    pub fn desde_graph6(
        codigo_g6: &str,
        pasos_propagacion: usize,
        semilla: u64,
    ) -> Result<Self, String> {
        let datos = decodificar_graph6(codigo_g6).map_err(|e| e.to_string())?;
        let n = datos.num_vertices;
        if n == 0 {
            return Err("El grafo no tiene neuronas (n = 0)".to_string());
        }

        let mut grados = vec![0usize; n];
        for &(u, v) in &datos.aristas {
            grados[u] += 1;
            grados[v] += 1;
        }

        let mut row_ptr = Vec::with_capacity(n + 1);
        let mut acum = 0usize;
        for &g in &grados {
            row_ptr.push(acum);
            acum += g;
        }
        row_ptr.push(acum);

        let total_dir = acum;
        let mut cursor = row_ptr[..n].to_vec();
        let mut src_idx = vec![0usize; total_dir];
        for &(u, v) in &datos.aristas {
            let pu = cursor[u];
            src_idx[pu] = v;
            cursor[u] += 1;

            let pv = cursor[v];
            src_idx[pv] = u;
            cursor[v] += 1;
        }

        let norm_grado: Vec<f64> = grados
            .iter()
            .map(|&g| 1.0 / ((g + 1) as f64).sqrt())
            .collect();

        // Inicialización determinista tipo Xavier (sin crates externos)
        let mut rng = semilla.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let mut siguiente_f64 = || -> f64 {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let bits = (rng >> 11) as f64 / ((1u64 << 53) as f64);
            bits * 2.0 - 1.0 // [-1.0, 1.0]
        };

        let escala_in = (1.0 / NUM_CARACTERISTICAS as f64).sqrt();
        let mut w_in = Vec::with_capacity(n * NUM_CARACTERISTICAS);
        for _ in 0..(n * NUM_CARACTERISTICAS) {
            w_in.push(siguiente_f64() * escala_in);
        }

        let grado_medio = (total_dir as f64 / n as f64).max(1.0);
        let escala_arista = 0.5 / (grado_medio + 1.0).sqrt();
        let mut w_aristas = Vec::with_capacity(total_dir);
        for _ in 0..total_dir {
            w_aristas.push(siguiente_f64() * escala_arista);
        }

        let escala_out = (1.0 / n as f64).sqrt();
        let mut w_out = Vec::with_capacity(n);
        for _ in 0..n {
            w_out.push(siguiente_f64() * escala_out);
        }

        Ok(RedGrafoNeuronal {
            num_neuronas: n,
            num_aristas_no_dirigidas: datos.aristas.len(),
            pasos_propagacion: pasos_propagacion.max(1),
            row_ptr,
            src_idx,
            norm_grado,
            w_in,
            b_in: vec![0.0; n],
            w_aristas,
            peso_inherente: vec![0.5; n],
            b_prop: vec![0.0; pasos_propagacion.max(1) * n],
            w_out,
            b_out: 0.0,
        })
    }

    /// Propagación hacia adelante sobre la topología del grafo usando buffers reutilizables.
    fn forward_con_buffers(&self, x: &[f64; NUM_CARACTERISTICAS], estados: &mut [Vec<f64>]) -> f64 {
        let n = self.num_neuronas;

        // Paso 0: proyección de las 14 características sobre cada neurona del grafo
        for u in 0..n {
            let base = u * NUM_CARACTERISTICAS;
            let mut z = self.b_in[u];
            for f in 0..NUM_CARACTERISTICAS {
                z += self.w_in[base + f] * x[f];
            }
            estados[0][u] = z.tanh();
        }

        // Pasos 1..=K: intercambio de mensajes exclusivamente por las aristas del grafo
        for k in 1..=self.pasos_propagacion {
            let b_off = (k - 1) * n;
            let (prev_slice, curr_slice) = estados.split_at_mut(k);
            let h_prev = &prev_slice[k - 1];
            let h_curr = &mut curr_slice[0];

            for u in 0..n {
                let mut agg = 0.0;
                for e in self.row_ptr[u]..self.row_ptr[u + 1] {
                    agg += self.w_aristas[e] * h_prev[self.src_idx[e]];
                }
                let z = self.b_prop[b_off + u]
                    + self.peso_inherente[u] * h_prev[u]
                    + self.norm_grado[u] * agg;
                h_curr[u] = z.tanh();
            }
        }

        // Lectura final con Sigmoide
        let inv_sqrt_n = 1.0 / (n as f64).sqrt();
        let h_final = &estados[self.pasos_propagacion];
        let mut z_out = self.b_out;
        for u in 0..n {
            z_out += self.w_out[u] * h_final[u];
        }
        z_out *= inv_sqrt_n;

        1.0 / (1.0 + (-z_out.clamp(-30.0, 30.0)).exp())
    }

    /// Devuelve la probabilidad `[0, 1]` de compatibilidad para un vector de 14 características.
    pub fn predecir_probabilidad(&self, x: &[f64; NUM_CARACTERISTICAS]) -> f64 {
        let mut estados = vec![vec![0.0; self.num_neuronas]; self.pasos_propagacion + 1];
        self.forward_con_buffers(x, &mut estados)
    }

    /// Paso completo forward + backpropagation a través de la topología del grafo (BCE + Sigmoide).
    fn entrenar_muestra(
        &mut self,
        x: &[f64; NUM_CARACTERISTICAS],
        y_real: f64,
        lr: f64,
        estados: &mut [Vec<f64>],
        grad_curr: &mut Vec<f64>,
        grad_prev: &mut Vec<f64>,
    ) {
        let n = self.num_neuronas;
        let inv_sqrt_n = 1.0 / (n as f64).sqrt();

        let y_hat = self.forward_con_buffers(x, estados);
        let delta_out = y_real - y_hat;

        // 1. Retropropagación desde la capa de salida hacia los estados finales h[K]
        {
            let h_final = &estados[self.pasos_propagacion];
            for u in 0..n {
                grad_curr[u] = delta_out * self.w_out[u] * inv_sqrt_n;
                self.w_out[u] = (self.w_out[u] + lr * delta_out * h_final[u] * inv_sqrt_n)
                    .clamp(-8.0, 8.0);
            }
            self.b_out = (self.b_out + lr * delta_out).clamp(-10.0, 10.0);
        }

        // 2. Retropropagación a través de las rondas topológicas k = K..=1 por las aristas del grafo
        for k in (1..=self.pasos_propagacion).rev() {
            grad_prev.fill(0.0);
            let b_off = (k - 1) * n;
            let h_prev = &estados[k - 1];
            let h_curr = &estados[k];

            for u in 0..n {
                let d_u = (grad_curr[u] * (1.0 - h_curr[u] * h_curr[u])).clamp(-5.0, 5.0);
                self.b_prop[b_off + u] = (self.b_prop[b_off + u] + lr * d_u).clamp(-8.0, 8.0);

                // Gradiente por memoria propia (peso inherente)
                let p_inh = self.peso_inherente[u];
                grad_prev[u] += d_u * p_inh;
                self.peso_inherente[u] = (p_inh + lr * d_u * h_prev[u]).clamp(-3.0, 3.0);

                // Gradiente a través de cada arista vecina del grafo
                let ng = self.norm_grado[u];
                let d_ng = d_u * ng;
                for e in self.row_ptr[u]..self.row_ptr[u + 1] {
                    let p = self.src_idx[e];
                    let w = self.w_aristas[e];
                    grad_prev[p] += d_ng * w;
                    self.w_aristas[e] = (w + lr * d_ng * h_prev[p]).clamp(-5.0, 5.0);
                }
            }

            std::mem::swap(grad_curr, grad_prev);
        }

        // 3. Retropropagación en la proyección de entrada (k = 0)
        let h0 = &estados[0];
        for u in 0..n {
            let d_u = (grad_curr[u] * (1.0 - h0[u] * h0[u])).clamp(-5.0, 5.0);
            self.b_in[u] = (self.b_in[u] + lr * d_u).clamp(-8.0, 8.0);
            let base = u * NUM_CARACTERISTICAS;
            for f in 0..NUM_CARACTERISTICAS {
                self.w_in[base + f] =
                    (self.w_in[base + f] + lr * d_u * x[f]).clamp(-8.0, 8.0);
            }
        }
    }
}

/// Resultado de evaluación de un grafo topológico completo en el torneo sobre Cupid Algorithm.
#[derive(Debug, Clone)]
pub struct EvaluacionGrafoCupid {
    pub origen_archivo: String,
    pub indice_en_archivo: usize,
    pub codigo_g6: String,
    pub mse_fase_perdida: f64,
    pub red: RedGrafoNeuronal,
    pub exactitud_val: f64,
    pub precision_val: f64,
    pub recall_val: f64,
    pub f1_val: f64,
    pub mse_val: f64,
    pub tiempo_entrenamiento: Duration,
}

/// Diagnóstico explicable sobre si una relación va por buen camino.
#[derive(Debug, Clone)]
pub struct DiagnosticoRelacion {
    pub probabilidad_buen_camino: f64,
    pub va_por_buen_camino: bool,
    pub veredicto: String,
    pub factores_a_favor: Vec<(String, f64)>,
    pub factores_a_mejorar: Vec<(String, f64)>,
}

/// Predictor entrenado compitiendo los **mejores grafos de cada archivo `.g6`**
/// como redes neuronales topológicas completas sobre `cupid_algorithm_dataset.csv`.
pub struct PredictorRelacionCupid {
    pub ganador: EvaluacionGrafoCupid,
    pub candidatos: Vec<EvaluacionGrafoCupid>,
    pub muestras_entrenamiento: usize,
    pub muestras_validacion: usize,
    pub tiempo_total_torneo: Duration,
}

impl PredictorRelacionCupid {
    /// Pone a competir en paralelo (usando todos los hilos de CPU) a los mejores grafos
    /// de cada archivo `.g6` como redes neuronales topológicas completas sobre Cupid Algorithm.
    pub fn entrenar_torneo_grafos<P: AsRef<Path>>(
        ruta_csv: P,
        grafos_candidatos: &[&ResultadoPerdida],
        pasos_propagacion: usize,
        epocas: usize,
        limite_train: Option<usize>,
        num_hilos: usize,
    ) -> Result<Self, String> {
        if grafos_candidatos.is_empty() {
            return Err("No hay grafos candidatos para el torneo Cupid".to_string());
        }

        let inicio_torneo = Instant::now();
        let muestras = cargar_dataset_cupid(ruta_csv)?;
        if muestras.len() < 20 {
            return Err("El dataset Cupid tiene muy pocas muestras".to_string());
        }

        // División 80% entrenamiento / 20% validación (20,000 parejas nunca vistas)
        let corte = (muestras.len() * 80) / 100;
        let train_completo = &muestras[..corte];
        let val = &muestras[corte..];
        let train = match limite_train {
            Some(lim) if lim < train_completo.len() => &train_completo[..lim],
            _ => train_completo,
        };

        let total = grafos_candidatos.len();
        let hilos = num_hilos.max(1).min(total);
        let siguiente = AtomicUsize::new(0);

        let resultados_hilos: Vec<Vec<EvaluacionGrafoCupid>> = thread::scope(|scope| {
            let mut handles = Vec::with_capacity(hilos);
            for _ in 0..hilos {
                let idx_ref = &siguiente;
                handles.push(scope.spawn(move || {
                    let mut locales = Vec::new();
                    loop {
                        let i = idx_ref.fetch_add(1, Ordering::Relaxed);
                        if i >= total {
                            break;
                        }
                        let cand = grafos_candidatos[i];
                        if let Ok(eval) = entrenar_y_evaluar_grafo(
                            cand,
                            pasos_propagacion,
                            epocas,
                            train,
                            val,
                            (i as u64) + 1,
                        ) {
                            locales.push(eval);
                        }
                    }
                    locales
                }));
            }
            handles
                .into_iter()
                .map(|h| h.join().expect("Hilo de torneo de grafos Cupid falló"))
                .collect()
        });

        let mut candidatos: Vec<EvaluacionGrafoCupid> = Vec::with_capacity(total);
        for mut vec_h in resultados_hilos {
            candidatos.append(&mut vec_h);
        }

        if candidatos.is_empty() {
            return Err("Ningún grafo candidato pudo entrenarse".to_string());
        }

        // Clasificación: mayor exactitud en validación -> mayor F1 -> menor MSE
        candidatos.sort_by(|a, b| {
            b.exactitud_val
                .total_cmp(&a.exactitud_val)
                .then_with(|| b.f1_val.total_cmp(&a.f1_val))
                .then_with(|| a.mse_val.total_cmp(&b.mse_val))
        });

        let ganador = candidatos[0].clone();

        Ok(PredictorRelacionCupid {
            ganador,
            candidatos,
            muestras_entrenamiento: train.len(),
            muestras_validacion: val.len(),
            tiempo_total_torneo: inicio_torneo.elapsed(),
        })
    }

    /// Evalúa una pareja usando la **red neuronal del grafo ganador** y calcula el impacto
    /// real (en puntos porcentuales) de cada característica mediante análisis de sensibilidad.
    pub fn evaluar_relacion(&self, pareja: &ParejaCupid) -> DiagnosticoRelacion {
        let vec_x = pareja.a_vector_caracteristicas();
        let mut x = [0.0f64; NUM_CARACTERISTICAS];
        x.copy_from_slice(&vec_x);

        let probabilidad = self.ganador.red.predecir_probabilidad(&x);
        let va_por_buen_camino = probabilidad >= 0.50;

        let veredicto = if probabilidad >= 0.75 {
            "VA POR MUY BUEN CAMINO (Alta compatibilidad)".to_string()
        } else if probabilidad >= 0.55 {
            "VA POR BUEN CAMINO (Buena compatibilidad)".to_string()
        } else if probabilidad >= 0.45 {
            "ZONA INTERMEDIA (Requiere comunicación y acuerdos)".to_string()
        } else {
            "SEÑALES DE ALERTA (Baja afinidad en factores clave)".to_string()
        };

        // Impacto real por perturbación: cuánto suma o resta cada rasgo frente a un valor neutro
        let neutros: [f64; NUM_CARACTERISTICAS] = [
            0.30, // diff_edad media
            0.25, // diff_edu media
            0.00, // misma_ubicacion (neutro = no coincidir)
            0.35, // dist_ubicacion media
            0.00, // misma_carrera
            0.00, // mismo_lenguaje_amor
            0.35, // diff_ambicion
            0.35, // diff_apertura
            0.35, // diff_extraversion
            0.35, // diff_amabilidad
            0.35, // diff_responsabilidad
            0.35, // diff_cronotipo
            0.35, // diff_espontaneidad
            0.35, // diff_expresividad
        ];

        let mut impactos: Vec<(String, f64)> = Vec::with_capacity(NUM_CARACTERISTICAS);
        for f in 0..NUM_CARACTERISTICAS {
            let mut x_neutro = x;
            x_neutro[f] = neutros[f];
            let prob_neutro = self.ganador.red.predecir_probabilidad(&x_neutro);
            let delta_pct = (probabilidad - prob_neutro) * 100.0;
            impactos.push((NOMBRES_CARACTERISTICAS[f].to_string(), delta_pct));
        }

        let mut factores_a_favor: Vec<(String, f64)> = impactos
            .iter()
            .filter(|(_, d)| *d > 0.05)
            .cloned()
            .collect();
        factores_a_favor.sort_by(|a, b| b.1.total_cmp(&a.1));
        factores_a_favor.truncate(3);

        impactos.sort_by(|a, b| a.1.total_cmp(&b.1));
        let factores_a_mejorar: Vec<(String, f64)> = impactos
            .into_iter()
            .filter(|(_, d)| *d < -0.05)
            .take(3)
            .collect();

        DiagnosticoRelacion {
            probabilidad_buen_camino: probabilidad,
            va_por_buen_camino,
            veredicto,
            factores_a_favor,
            factores_a_mejorar,
        }
    }

    /// Imprime la tabla comparativa del torneo entre los mejores grafos de cada `.g6` en Cupid.
    pub fn mostrar_resumen_entrenamiento(&self) {
        println!(
            "\n=== TORNEO DE REDES DE GRAFOS COMPLETOS EN CUPID ALGORITHM ({} topologías .g6 | {:.2}s) ===",
            self.candidatos.len(),
            self.tiempo_total_torneo.as_secs_f64()
        );
        println!(
            "Dataset: {} parejas entrenamiento | {} parejas validación (sin fuga de score/meses)\n",
            self.muestras_entrenamiento, self.muestras_validacion
        );

        println!("--- Ranking de topologías .g6 entrenadas como Red Neuronal de Grafo ---");
        for (i, c) in self.candidatos.iter().enumerate() {
            let marca = if i == 0 { "★ GANADOR" } else { "         " };
            println!(
                "{} {:>2}. {:<18} #{:<4} | V={:<3} E={:<4} | Acc: {:>6.2}% | F1: {:>5.3} | Prec: {:>5.3} | Rec: {:>5.3} | MSE: {:.4} | t: {:.2}s",
                marca,
                i + 1,
                c.origen_archivo,
                c.indice_en_archivo,
                c.red.num_neuronas,
                c.red.num_aristas_no_dirigidas,
                c.exactitud_val * 100.0,
                c.f1_val,
                c.precision_val,
                c.recall_val,
                c.mse_val,
                c.tiempo_entrenamiento.as_secs_f64()
            );
        }

        println!(
            "\nRed de Grafo seleccionada: {} #{} ({} neuronas, {} aristas, {} pasos de propagación | Acc: {:.2}% | MSE: {:.4})",
            self.ganador.origen_archivo,
            self.ganador.indice_en_archivo,
            self.ganador.red.num_neuronas,
            self.ganador.red.num_aristas_no_dirigidas,
            self.ganador.red.pasos_propagacion,
            self.ganador.exactitud_val * 100.0,
            self.ganador.mse_val
        );
    }

    /// Imprime el diagnóstico completo de una pareja evaluada con el grafo ganador.
    pub fn mostrar_diagnostico(&self, etiqueta: &str, pareja: &ParejaCupid) {
        let diag = self.evaluar_relacion(pareja);
        println!("\n--- Diagnóstico de relación: {} ---", etiqueta);
        println!(
            "Probabilidad de ir por buen camino: {:.2}%",
            diag.probabilidad_buen_camino * 100.0
        );
        println!(
            "¿Va por buen camino?: {} -> {}",
            if diag.va_por_buen_camino { "SÍ" } else { "NO" },
            diag.veredicto
        );

        if !diag.factores_a_favor.is_empty() {
            println!("  Puntos fuertes detectados (efecto en probabilidad):");
            for (nombre, impacto) in &diag.factores_a_favor {
                println!("    + {} ({:+.2}%)", nombre, impacto);
            }
        }
        if !diag.factores_a_mejorar.is_empty() {
            println!("  Puntos de fricción / a cuidar (efecto en probabilidad):");
            for (nombre, impacto) in &diag.factores_a_mejorar {
                println!("    - {} ({:+.2}%)", nombre, impacto);
            }
        }
    }
}

fn entrenar_y_evaluar_grafo(
    candidato: &ResultadoPerdida,
    pasos_propagacion: usize,
    epocas: usize,
    train: &[MuestraCupid],
    val: &[MuestraCupid],
    semilla: u64,
) -> Result<EvaluacionGrafoCupid, String> {
    let inicio = Instant::now();
    let mut red = RedGrafoNeuronal::desde_graph6(&candidato.codigo_g6, pasos_propagacion, semilla)?;
    let n = red.num_neuronas;

    let mut estados = vec![vec![0.0; n]; red.pasos_propagacion + 1];
    let mut grad_curr = vec![0.0; n];
    let mut grad_prev = vec![0.0; n];

    // Escalado suave de tasa de aprendizaje según tamaño del grafo para estabilidad
    let lr_base = 0.015 / ((n as f64 / 12.0).max(1.0)).sqrt();

    for epoca in 0..epocas {
        let lr = lr_base / (1.0 + 0.35 * epoca as f64);
        for muestra in train {
            red.entrenar_muestra(
                &muestra.caracteristicas,
                muestra.compatible,
                lr,
                &mut estados,
                &mut grad_curr,
                &mut grad_prev,
            );
        }
    }

    // Evaluación en las 20,000 parejas de validación
    let mut tp = 0usize;
    let mut tn = 0usize;
    let mut fp = 0usize;
    let mut fn_ = 0usize;
    let mut suma_mse = 0.0;

    for muestra in val {
        let prob = red.forward_con_buffers(&muestra.caracteristicas, &mut estados);
        let pred = prob >= 0.5;
        let real = muestra.compatible >= 0.5;

        let err = muestra.compatible - prob;
        suma_mse += 0.5 * err * err;

        match (pred, real) {
            (true, true) => tp += 1,
            (false, false) => tn += 1,
            (true, false) => fp += 1,
            (false, true) => fn_ += 1,
        }
    }

    let total = val.len() as f64;
    let exactitud_val = (tp + tn) as f64 / total;
    let precision_val = if tp + fp > 0 {
        tp as f64 / (tp + fp) as f64
    } else {
        0.0
    };
    let recall_val = if tp + fn_ > 0 {
        tp as f64 / (tp + fn_) as f64
    } else {
        0.0
    };
    let f1_val = if precision_val + recall_val > 0.0 {
        2.0 * precision_val * recall_val / (precision_val + recall_val)
    } else {
        0.0
    };

    Ok(EvaluacionGrafoCupid {
        origen_archivo: candidato.origen_archivo.clone(),
        indice_en_archivo: candidato.indice_en_archivo,
        codigo_g6: candidato.codigo_g6.clone(),
        mse_fase_perdida: candidato.mse_final,
        red,
        exactitud_val,
        precision_val,
        recall_val,
        f1_val,
        mse_val: suma_mse / total,
        tiempo_entrenamiento: inicio.elapsed(),
    })
}

/// Carga y preprocesa `cupid_algorithm_dataset.csv` en modo streaming.
pub fn cargar_dataset_cupid<P: AsRef<Path>>(ruta: P) -> Result<Vec<MuestraCupid>, String> {
    let archivo = File::open(ruta.as_ref())
        .map_err(|e| format!("No se pudo abrir '{}': {}", ruta.as_ref().display(), e))?;
    let lector = BufReader::new(archivo);
    let mut muestras = Vec::new();

    for (idx, linea_res) in lector.lines().enumerate() {
        let linea = linea_res.map_err(|e| format!("Error leyendo línea {}: {}", idx + 1, e))?;
        if idx == 0 || linea.trim().is_empty() {
            continue;
        }

        let cols: Vec<&str> = linea.split(',').collect();
        if cols.len() < 30 {
            return Err(format!(
                "Línea {} incompleta: se esperaban 30 columnas y llegaron {}",
                idx + 1,
                cols.len()
            ));
        }

        let parse_f = |i: usize| -> Result<f64, String> {
            cols[i]
                .trim()
                .parse::<f64>()
                .map_err(|e| format!("Error numérico en línea {}, col {}: {}", idx + 1, i, e))
        };
        let parse_u8 = |i: usize| -> Result<u8, String> {
            cols[i]
                .trim()
                .parse::<u8>()
                .map_err(|e| format!("Error entero en línea {}, col {}: {}", idx + 1, i, e))
        };

        let a_edad = parse_f(1)?;
        let a_edu = parse_u8(2)?;
        let a_ubi = cols[3].trim();
        let a_car = cols[4].trim();
        let a_amb = parse_f(5)?;
        let a_ape = parse_f(6)?;
        let a_ext = parse_f(7)?;
        let a_ama = parse_f(8)?;
        let a_res = parse_f(9)?;
        let a_cro = parse_f(10)?;
        let a_esp = parse_f(11)?;
        let a_amo = cols[12].trim();
        let a_exp = parse_f(13)?;

        let b_edad = parse_f(14)?;
        let b_edu = parse_u8(15)?;
        let b_ubi = cols[16].trim();
        let b_car = cols[17].trim();
        let b_amb = parse_f(18)?;
        let b_ape = parse_f(19)?;
        let b_ext = parse_f(20)?;
        let b_ama = parse_f(21)?;
        let b_res = parse_f(22)?;
        let b_cro = parse_f(23)?;
        let b_esp = parse_f(24)?;
        let b_amo = cols[25].trim();
        let b_exp = parse_f(26)?;

        let compatible = parse_f(28)?;

        let caracteristicas = [
            ((a_edad - b_edad).abs() / 37.0).clamp(0.0, 1.5),
            ((a_edu as f64 - b_edu as f64).abs() / 4.0).clamp(0.0, 1.0),
            if a_ubi.eq_ignore_ascii_case(b_ubi) {
                1.0
            } else {
                0.0
            },
            (valor_ubicacion(a_ubi) - valor_ubicacion(b_ubi)).abs(),
            if a_car.eq_ignore_ascii_case(b_car) {
                1.0
            } else {
                0.0
            },
            if a_amo.eq_ignore_ascii_case(b_amo) {
                1.0
            } else {
                0.0
            },
            (a_amb - b_amb).abs(),
            (a_ape - b_ape).abs(),
            (a_ext - b_ext).abs(),
            (a_ama - b_ama).abs(),
            (a_res - b_res).abs(),
            (a_cro - b_cro).abs(),
            (a_esp - b_esp).abs(),
            (a_exp - b_exp).abs(),
        ];

        muestras.push(MuestraCupid {
            caracteristicas,
            compatible,
        });
    }

    Ok(muestras)
}

/// Permite al usuario ingresar los datos de su propia relación desde consola al final del experimento.
pub fn leer_pareja_interactiva() -> Option<ParejaCupid> {
    print!("\n¿Deseas evaluar TU propia relación ingresando tus datos ahora? (s/N): ");
    let _ = io::stdout().flush();

    let mut resp = String::new();
    match io::stdin().read_line(&mut resp) {
        Ok(0) | Err(_) => return None,
        Ok(_) => {}
    }

    let r = resp.trim().to_lowercase();
    if r != "s" && r != "si" && r != "sí" {
        return None;
    }

    println!("\nIngresa los datos (presiona Enter para usar el valor entre corchetes):");
    let persona_a = leer_perfil("TU PERFIL (Persona A)", 24.0, 3, "Urban", "Tech", "Quality Time")?;
    let persona_b = leer_perfil(
        "PERFIL DE TU PAREJA (Persona B)",
        24.0,
        3,
        "Urban",
        "Science",
        "Quality Time",
    )?;

    Some(ParejaCupid {
        persona_a,
        persona_b,
    })
}

fn leer_perfil(
    titulo: &str,
    edad_def: f64,
    edu_def: u8,
    ubi_def: &str,
    carrera_def: &str,
    amor_def: &str,
) -> Option<PerfilPersona> {
    println!("\n=== {} ===", titulo);
    let edad = leer_f64("Edad (18-55)", edad_def)?;
    let educacion = leer_u8("Educación (1=Secundaria .. 5=Doctorado)", edu_def)?;
    let ubicacion = leer_texto("Ubicación (Urban / Suburban / Rural)", ubi_def)?;
    let campo_carrera = leer_texto(
        "Carrera (Tech/Engineering/Science/Finance/Law/Healthcare/Education/Marketing/Creative Arts/Entrepreneurship)",
        carrera_def,
    )?;
    let ambicion_carrera = leer_f64("Ambición profesional (0.0 - 1.0)", 0.70)?;
    let apertura = leer_f64("Apertura a experiencias (0.0 - 1.0)", 0.70)?;
    let extraversion = leer_f64("Extraversión (0.0 - 1.0)", 0.60)?;
    let amabilidad = leer_f64("Amabilidad (0.0 - 1.0)", 0.75)?;
    let responsabilidad = leer_f64("Responsabilidad (0.0 - 1.0)", 0.75)?;
    let cronotipo = leer_f64("Cronotipo (0.0=madrugador .. 1.0=nocturno)", 0.50)?;
    let espontaneidad = leer_f64("Espontaneidad (0.0 - 1.0)", 0.65)?;
    let lenguaje_amor = leer_texto(
        "Lenguaje del amor (Quality Time / Words of Affirmation / Physical Touch / Acts of Service / Receiving Gifts)",
        amor_def,
    )?;
    let expresividad_emocional = leer_f64("Expresividad emocional (0.0 - 1.0)", 0.75)?;

    Some(PerfilPersona {
        edad,
        educacion,
        ubicacion,
        campo_carrera,
        ambicion_carrera,
        apertura,
        extraversion,
        amabilidad,
        responsabilidad,
        cronotipo,
        espontaneidad,
        lenguaje_amor,
        expresividad_emocional,
    })
}

fn leer_texto(prompt: &str, defecto: &str) -> Option<String> {
    print!("  {} [{}]: ", prompt, defecto);
    let _ = io::stdout().flush();
    let mut s = String::new();
    if io::stdin().read_line(&mut s).ok()? == 0 {
        return None;
    }
    let t = s.trim();
    Some(if t.is_empty() {
        defecto.to_string()
    } else {
        t.to_string()
    })
}

fn leer_f64(prompt: &str, defecto: f64) -> Option<f64> {
    let t = leer_texto(prompt, &format!("{:.2}", defecto))?;
    Some(t.parse::<f64>().unwrap_or(defecto))
}

fn leer_u8(prompt: &str, defecto: u8) -> Option<u8> {
    let t = leer_texto(prompt, &defecto.to_string())?;
    Some(t.parse::<u8>().unwrap_or(defecto))
}

fn valor_ubicacion(ubicacion: &str) -> f64 {
    if ubicacion.eq_ignore_ascii_case("rural") {
        0.0
    } else if ubicacion.eq_ignore_ascii_case("suburban") {
        0.5
    } else {
        1.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy_res(archivo: &str, idx: usize, g6: &str) -> ResultadoPerdida {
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
    fn entrenar_torneo_grafos_cupid_y_predecir_parejas() {
        let ruta = Path::new("src/base_de_datos_Entrenamiento/cupid_algorithm_dataset.csv");
        if !ruta.exists() {
            return;
        }

        let g1 = dummy_res("Petersen.g6", 1, "IheA@GUAo");
        let g2 = dummy_res("CicloC5.g6", 1, "DqK");
        let g3 = dummy_res("CuboQ3.g6", 1, "Gr`HOk");
        let candidatos = [&g1, &g2, &g3];

        let predictor =
            PredictorRelacionCupid::entrenar_torneo_grafos(ruta, &candidatos, 2, 2, Some(8_000), 4)
                .expect("Torneo de grafos Cupid exitoso");

        assert_eq!(predictor.candidatos.len(), 3);
        assert_eq!(predictor.muestras_validacion, 20_000);
        assert!(predictor.ganador.exactitud_val > 0.68);

        let pareja_afin = ParejaCupid {
            persona_a: PerfilPersona {
                edad: 25.0,
                educacion: 3,
                ubicacion: "Urban".to_string(),
                campo_carrera: "Tech".to_string(),
                ambicion_carrera: 0.75,
                apertura: 0.70,
                extraversion: 0.65,
                amabilidad: 0.80,
                responsabilidad: 0.78,
                cronotipo: 0.45,
                espontaneidad: 0.65,
                lenguaje_amor: "Quality Time".to_string(),
                expresividad_emocional: 0.78,
            },
            persona_b: PerfilPersona {
                edad: 26.0,
                educacion: 3,
                ubicacion: "Urban".to_string(),
                campo_carrera: "Tech".to_string(),
                ambicion_carrera: 0.72,
                apertura: 0.68,
                extraversion: 0.62,
                amabilidad: 0.82,
                responsabilidad: 0.75,
                cronotipo: 0.48,
                espontaneidad: 0.60,
                lenguaje_amor: "Quality Time".to_string(),
                expresividad_emocional: 0.75,
            },
        };

        let pareja_opuesta = ParejaCupid {
            persona_a: PerfilPersona {
                edad: 21.0,
                educacion: 1,
                ubicacion: "Rural".to_string(),
                campo_carrera: "Creative Arts".to_string(),
                ambicion_carrera: 0.10,
                apertura: 0.15,
                extraversion: 0.90,
                amabilidad: 0.15,
                responsabilidad: 0.15,
                cronotipo: 0.95,
                espontaneidad: 0.95,
                lenguaje_amor: "Physical Touch".to_string(),
                expresividad_emocional: 0.95,
            },
            persona_b: PerfilPersona {
                edad: 50.0,
                educacion: 5,
                ubicacion: "Urban".to_string(),
                campo_carrera: "Law".to_string(),
                ambicion_carrera: 0.95,
                apertura: 0.90,
                extraversion: 0.10,
                amabilidad: 0.90,
                responsabilidad: 0.95,
                cronotipo: 0.05,
                espontaneidad: 0.10,
                lenguaje_amor: "Receiving Gifts".to_string(),
                expresividad_emocional: 0.10,
            },
        };

        let diag_afin = predictor.evaluar_relacion(&pareja_afin);
        let diag_opuesta = predictor.evaluar_relacion(&pareja_opuesta);

        assert!(diag_afin.va_por_buen_camino);
        assert!(!diag_opuesta.va_por_buen_camino);
        assert!(diag_afin.probabilidad_buen_camino > diag_opuesta.probabilidad_buen_camino + 0.4);
    }
}
