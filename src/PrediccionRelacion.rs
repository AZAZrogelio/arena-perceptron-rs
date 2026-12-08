use crate::AnalisisDePerdida::ResultadoPerdida;
use crate::Graph6::decodificar_graph6;
use crate::estadisticas::{Estadisticas, PerfilTopologia};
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

const NOMBRES_FACTORES_FAVOR: [&str; 14] = [
    "Cercanía de edad",
    "Nivel educativo compatible",
    "Misma ubicación",
    "Entorno de vida compatible",
    "Mismo campo profesional",
    "Mismo lenguaje del amor",
    "Afinidad en ambición profesional",
    "Afinidad en apertura a experiencias",
    "Afinidad en extraversión",
    "Afinidad en amabilidad y empatía",
    "Afinidad en responsabilidad",
    "Afinidad en horario/cronotipo",
    "Afinidad en espontaneidad",
    "Afinidad en expresividad emocional",
];

const NOMBRES_FACTORES_FRICCION: [&str; 14] = [
    "Brecha de edad",
    "Diferencia de nivel educativo",
    "Ubicación distinta",
    "Distancia de entorno (Rural vs Urbano)",
    "Campos profesionales distintos",
    "Lenguaje del amor distinto",
    "Diferencia de ambición profesional",
    "Diferencia de apertura a experiencias",
    "Diferencia de extraversión",
    "Diferencia de amabilidad",
    "Diferencia de responsabilidad",
    "Diferencia de horario/cronotipo",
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

        let edad_a = a.edad.clamp(18.0, 100.0);
        let edad_b = b.edad.clamp(18.0, 100.0);
        let edu_a = a.educacion.clamp(1, 5) as f64;
        let edu_b = b.educacion.clamp(1, 5) as f64;

        let ubi_a = normalizar_ubicacion(&a.ubicacion);
        let ubi_b = normalizar_ubicacion(&b.ubicacion);

        let diff_edad = ((edad_a - edad_b).abs() / 37.0).clamp(0.0, 1.5);
        let diff_edu = ((edu_a - edu_b).abs() / 4.0).clamp(0.0, 1.0);
        let misma_ubicacion = if ubi_a == ubi_b { 1.0 } else { 0.0 };
        let dist_ubicacion = (valor_ubicacion(ubi_a) - valor_ubicacion(ubi_b)).abs();
        let misma_carrera = if a.campo_carrera.trim().eq_ignore_ascii_case(b.campo_carrera.trim()) {
            1.0
        } else {
            0.0
        };
        let mismo_lenguaje = if a.lenguaje_amor.trim().eq_ignore_ascii_case(b.lenguaje_amor.trim()) {
            1.0
        } else {
            0.0
        };

        let diff_clamp = |x: f64, y: f64| (x.clamp(0.0, 1.0) - y.clamp(0.0, 1.0)).abs();

        vec![
            diff_edad,
            diff_edu,
            misma_ubicacion,
            dist_ubicacion,
            misma_carrera,
            mismo_lenguaje,
            diff_clamp(a.ambicion_carrera, b.ambicion_carrera),
            diff_clamp(a.apertura, b.apertura),
            diff_clamp(a.extraversion, b.extraversion),
            diff_clamp(a.amabilidad, b.amabilidad),
            diff_clamp(a.responsabilidad, b.responsabilidad),
            diff_clamp(a.cronotipo, b.cronotipo),
            diff_clamp(a.espontaneidad, b.espontaneidad),
            diff_clamp(a.expresividad_emocional, b.expresividad_emocional),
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

        // Lectura final con Sigmoide (el sesgo b_out NO se encoge con inv_sqrt_n)
        let inv_sqrt_n = 1.0 / (n as f64).sqrt();
        let h_final = &estados[self.pasos_propagacion];
        let mut suma_out = 0.0;
        for u in 0..n {
            suma_out += self.w_out[u] * h_final[u];
        }
        let z_out = self.b_out + suma_out * inv_sqrt_n;

        1.0 / (1.0 + (-z_out.clamp(-30.0, 30.0)).exp())
    }

    /// Devuelve la probabilidad `[0, 1]` de compatibilidad para un vector de 14 características.
    pub fn predecir_probabilidad(&self, x: &[f64; NUM_CARACTERISTICAS]) -> f64 {
        let mut estados = vec![vec![0.0; self.num_neuronas]; self.pasos_propagacion + 1];
        self.forward_con_buffers(x, &mut estados)
    }

    /// Paso completo forward + backpropagation a través de la topología del grafo (BCE + Sigmoide).
    /// Acumula los gradientes de pesos compartidos (`w_aristas` y `peso_inherente`) durante todos
    /// los pasos `k = K..=1` antes de actualizarlos, evitando corrupción de BPTT.
    #[allow(clippy::too_many_arguments)]
    fn entrenar_muestra(
        &mut self,
        x: &[f64; NUM_CARACTERISTICAS],
        y_real: f64,
        lr: f64,
        estados: &mut [Vec<f64>],
        grad_curr: &mut Vec<f64>,
        grad_prev: &mut Vec<f64>,
        grad_peso_inh: &mut [f64],
        grad_w_aristas: &mut [f64],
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

        // 2. Retropropagación a través de las rondas topológicas k = K..=1 sin mutar pesos compartidos
        grad_peso_inh.fill(0.0);
        grad_w_aristas.fill(0.0);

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
                grad_peso_inh[u] += d_u * h_prev[u];

                // Gradiente a través de cada arista vecina del grafo
                let ng = self.norm_grado[u];
                let d_ng = d_u * ng;
                for e in self.row_ptr[u]..self.row_ptr[u + 1] {
                    let p = self.src_idx[e];
                    let w = self.w_aristas[e];
                    grad_prev[p] += d_ng * w;
                    grad_w_aristas[e] += d_ng * h_prev[p];
                }
            }

            std::mem::swap(grad_curr, grad_prev);
        }

        // Aplicamos actualizaciones acumuladas de los pesos compartidos tras completar BPTT
        for u in 0..n {
            self.peso_inherente[u] =
                (self.peso_inherente[u] + lr * grad_peso_inh[u].clamp(-5.0, 5.0)).clamp(-3.0, 3.0);
        }
        for e in 0..self.w_aristas.len() {
            self.w_aristas[e] =
                (self.w_aristas[e] + lr * grad_w_aristas[e].clamp(-5.0, 5.0)).clamp(-5.0, 5.0);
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

    /// Busca una red neuronal entrenada por su archivo `.g6` e índice dentro del archivo.
    pub fn buscar_candidato(&self, archivo: &str, indice: usize) -> Option<&EvaluacionGrafoCupid> {
        self.candidatos
            .iter()
            .find(|c| c.origen_archivo == archivo && c.indice_en_archivo == indice)
    }

    /// Evalúa una pareja usando la **red neuronal del grafo ganador** y calcula el impacto
    /// real (en puntos porcentuales) de cada característica mediante análisis de sensibilidad.
    pub fn evaluar_relacion(&self, pareja: &ParejaCupid) -> DiagnosticoRelacion {
        self.evaluar_relacion_con(&self.ganador, pareja)
    }

    /// Evalúa una pareja usando una **red neuronal topológica específica** elegida por el usuario.
    pub fn evaluar_relacion_con(
        &self,
        candidato: &EvaluacionGrafoCupid,
        pareja: &ParejaCupid,
    ) -> DiagnosticoRelacion {
        let vec_x = pareja.a_vector_caracteristicas();
        let mut x = [0.0f64; NUM_CARACTERISTICAS];
        x.copy_from_slice(&vec_x);

        let probabilidad = candidato.red.predecir_probabilidad(&x);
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

        // Medias empíricas del dataset Cupid para medir el impacto real de cada rasgo frente al promedio
        let neutros: [f64; NUM_CARACTERISTICAS] = [
            0.34, // diff_edad media (~12.6 años / 37)
            0.31, // diff_edu media (~1.23 / 4)
            0.40, // misma_ubicacion (40% coincide)
            0.35, // dist_ubicacion media
            0.10, // misma_carrera (10% coincide)
            0.20, // mismo_lenguaje_amor (20% coincide)
            0.20, // diff_ambicion media
            0.25, // diff_apertura media
            0.25, // diff_extraversion media
            0.25, // diff_amabilidad media
            0.25, // diff_responsabilidad media
            0.25, // diff_cronotipo media
            0.25, // diff_espontaneidad media
            0.25, // diff_expresividad media
        ];

        let mut impactos_favor: Vec<(String, f64)> = Vec::new();
        let mut impactos_friccion: Vec<(String, f64)> = Vec::new();
        for f in 0..NUM_CARACTERISTICAS {
            let mut x_neutro = x;
            x_neutro[f] = neutros[f];
            let prob_neutro = candidato.red.predecir_probabilidad(&x_neutro);
            let delta_pct = (probabilidad - prob_neutro) * 100.0;
            if delta_pct > 0.05 {
                impactos_favor.push((NOMBRES_FACTORES_FAVOR[f].to_string(), delta_pct));
            } else if delta_pct < -0.05 {
                impactos_friccion.push((NOMBRES_FACTORES_FRICCION[f].to_string(), delta_pct));
            }
        }

        impactos_favor.sort_by(|a, b| b.1.total_cmp(&a.1));
        impactos_favor.truncate(3);

        impactos_friccion.sort_by(|a, b| a.1.total_cmp(&b.1));
        impactos_friccion.truncate(3);

        DiagnosticoRelacion {
            probabilidad_buen_camino: probabilidad,
            va_por_buen_camino,
            veredicto,
            factores_a_favor: impactos_favor,
            factores_a_mejorar: impactos_friccion,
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
        self.mostrar_diagnostico_con(etiqueta, &self.ganador, None, pareja);
    }

    /// Imprime el diagnóstico completo de una pareja evaluada con la topología elegida.
    pub fn mostrar_diagnostico_con(
        &self,
        etiqueta: &str,
        candidato: &EvaluacionGrafoCupid,
        perfil_stats: Option<&PerfilTopologia>,
        pareja: &ParejaCupid,
    ) {
        let diag = self.evaluar_relacion_con(candidato, pareja);
        let pct = diag.probabilidad_buen_camino * 100.0;

        println!("\n╔════════════════════════════════════════════════════════════════════════════════╗");
        println!("║  DIAGNÓSTICO DE RELACIÓN: {:<53}║", truncar_simple(etiqueta, 53));
        println!("╚════════════════════════════════════════════════════════════════════════════════╝");
        if let Some(p) = perfil_stats {
            println!(
                "  Red neuronal usada : {} #{} ({} | V={}, E={})",
                candidato.origen_archivo,
                candidato.indice_en_archivo,
                p.tipo_topologia,
                candidato.red.num_neuronas,
                candidato.red.num_aristas_no_dirigidas
            );
            println!(
                "  Métricas de la red : Global {:.1}/100 | Cupid Acc {:.2}% | Mem {:.2} | XOR {:.1}% | Rob {:.1}%",
                p.puntaje_global,
                candidato.exactitud_val * 100.0,
                p.capacidad_memoria,
                p.exactitud_xor_temporal * 100.0,
                p.robustez_fallo * 100.0
            );
        } else {
            println!(
                "  Red neuronal usada : {} #{} (V={}, E={} | Cupid Acc {:.2}%)",
                candidato.origen_archivo,
                candidato.indice_en_archivo,
                candidato.red.num_neuronas,
                candidato.red.num_aristas_no_dirigidas,
                candidato.exactitud_val * 100.0
            );
        }

        println!(
            "\n  Compatibilidad     : {} {:>6.2}%",
            barra_compatibilidad(diag.probabilidad_buen_camino),
            pct
        );
        println!(
            "  ¿Va por buen camino?: {} -> {}",
            if diag.va_por_buen_camino { "SÍ" } else { "NO" },
            diag.veredicto
        );

        if !diag.factores_a_favor.is_empty() {
            println!("\n  Puntos fuertes detectados (efecto en probabilidad):");
            for (nombre, impacto) in &diag.factores_a_favor {
                println!("    + {} ({:+.2}%)", nombre, impacto);
            }
        }
        if !diag.factores_a_mejorar.is_empty() {
            println!("\n  Puntos de fricción / a cuidar (efecto en probabilidad):");
            for (nombre, impacto) in &diag.factores_a_mejorar {
                println!("    - {} ({:+.2}%)", nombre, impacto);
            }
        }
    }

    /// Evalúa la misma pareja en varias de las mejores topologías de `Estadisticas` y muestra el consenso.
    pub fn mostrar_comparativa_top(
        &self,
        etiqueta: &str,
        pareja: &ParejaCupid,
        seleccion: &[(&EvaluacionGrafoCupid, &PerfilTopologia)],
    ) {
        if seleccion.is_empty() {
            return;
        }
        println!("\n╔════════════════════════════════════════════════════════════════════════════════════════╗");
        println!(
            "║  COMPARATIVA DE CONSENSO ({} MEJORES REDES DE ESTADÍSTICAS): {:<27}║",
            seleccion.len(),
            truncar_simple(etiqueta, 27)
        );
        println!("╚════════════════════════════════════════════════════════════════════════════════════════╝");

        let mut suma_prob = 0.0;
        let mut votos_si = 0usize;

        for (i, &(cand, perfil)) in seleccion.iter().enumerate() {
            let diag = self.evaluar_relacion_con(cand, pareja);
            suma_prob += diag.probabilidad_buen_camino;
            if diag.va_por_buen_camino {
                votos_si += 1;
            }
            println!(
                "  {}. {:<22} #{:<4} [Glob {:>5.1} | Acc {:>5.2}%] -> {} {:>6.2}% ({})",
                i + 1,
                truncar_simple(&cand.origen_archivo, 22),
                cand.indice_en_archivo,
                perfil.puntaje_global,
                cand.exactitud_val * 100.0,
                barra_compatibilidad(diag.probabilidad_buen_camino),
                diag.probabilidad_buen_camino * 100.0,
                if diag.va_por_buen_camino { "SÍ" } else { "NO" }
            );
        }

        let promedio = suma_prob / seleccion.len() as f64;
        println!(
            "\n  Consenso promedio  : {} {:>6.2}% ({}/{} redes predicen BUEN CAMINO)",
            barra_compatibilidad(promedio),
            promedio * 100.0,
            votos_si,
            seleccion.len()
        );
        // Mostramos el desglose detallado de factores usando la red #1 de Estadísticas
        let (top_cand, top_perfil) = seleccion[0];
        self.mostrar_diagnostico_con(
            &format!("{} (detalle #1 Estadísticas)", etiqueta),
            top_cand,
            Some(top_perfil),
            pareja,
        );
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
    let mut grad_peso_inh = vec![0.0; n];
    let mut grad_w_aristas = vec![0.0; red.w_aristas.len()];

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
                &mut grad_peso_inh,
                &mut grad_w_aristas,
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

/// Rango de edades seleccionables mediante opciones numéricas 1..=6.
const OPCIONES_EDAD: [(&str, f64); 6] = [
    ("18 - 22 años", 20.0),
    ("23 - 27 años", 25.0),
    ("28 - 34 años", 31.0),
    ("35 - 42 años", 38.5),
    ("43 - 50 años", 46.5),
    ("51 - 55+ años", 53.0),
];

/// Niveles educativos seleccionables mediante opciones numéricas 1..=5.
const OPCIONES_EDUCACION: [(&str, u8); 5] = [
    ("Secundaria / Bachillerato", 1),
    ("Técnico / Universitario en curso", 2),
    ("Licenciatura / Grado universitario", 3),
    ("Maestría / Posgrado", 4),
    ("Doctorado", 5),
];

/// Ubicaciones seleccionables mediante opciones numéricas 1..=3.
const OPCIONES_UBICACION: [(&str, &str); 3] = [
    ("Urbana (ciudad)", "Urban"),
    ("Suburbana (zona residencial / periferia)", "Suburban"),
    ("Rural (campo / pueblo)", "Rural"),
];

/// Campos profesionales del dataset Cupid seleccionables mediante opciones 1..=10.
const OPCIONES_CARRERA: [(&str, &str); 10] = [
    ("Tecnología / Software", "Tech"),
    ("Ingeniería", "Engineering"),
    ("Ciencias", "Science"),
    ("Finanzas / Economía", "Finance"),
    ("Derecho / Leyes", "Law"),
    ("Salud / Medicina", "Healthcare"),
    ("Educación / Docencia", "Education"),
    ("Marketing / Publicidad", "Marketing"),
    ("Artes Creativas / Diseño", "Creative Arts"),
    ("Emprendimiento / Negocios", "Entrepreneurship"),
];

/// Lenguajes del amor del dataset Cupid seleccionables mediante opciones 1..=5.
const OPCIONES_LENGUAJE_AMOR: [(&str, &str); 5] = [
    ("Tiempo de calidad", "Quality Time"),
    ("Palabras de afirmación", "Words of Affirmation"),
    ("Contacto físico", "Physical Touch"),
    ("Actos de servicio", "Acts of Service"),
    ("Recibir regalos / Detalles", "Receiving Gifts"),
];

/// Escala Likert de 5 niveles (1..=5) mapeada al dominio `[0.0, 1.0]` del modelo.
const VALORES_ESCALA_5: [f64; 5] = [0.10, 0.30, 0.50, 0.70, 0.90];

enum ModoEvaluacion<'a> {
    UnaNeurona(&'a EvaluacionGrafoCupid, &'a PerfilTopologia),
    ConsensoTop5,
}

/// Interfaz interactiva de consola para:
/// 1. Elegir qué red neuronal/topología (de las mejor evaluadas en `Estadisticas`) deseas usar.
/// 2. Responder el cuestionario completo seleccionando únicamente opciones numéricas `1, 2, 3, 4...`.
/// 3. Probar la misma pareja en otras topologías o comparar el consenso del Top 5 sin repetir preguntas.
///
/// Devuelve `true` si hubo sesión interactiva y `false` si la entrada estándar estaba cerrada (EOF).
pub fn ejecutar_interfaz_relacion(
    predictor: &PredictorRelacionCupid,
    stats: &Estadisticas,
) -> bool {
    // Construimos la lista ordenada según el ranking de Estadísticas (mejores primero)
    let mut disponibles: Vec<(&EvaluacionGrafoCupid, &PerfilTopologia)> = Vec::new();
    for perfil in &stats.perfiles {
        if let Some(cand) = predictor.buscar_candidato(&perfil.origen_archivo, perfil.indice_en_archivo)
        {
            disponibles.push((cand, perfil));
        }
    }

    if disponibles.is_empty() {
        eprintln!("No hay topologías entrenadas disponibles para la interfaz interactiva.");
        return false;
    }

    let mut pareja_actual: Option<ParejaCupid> = None;
    let mut interaccion_iniciada = false;

    loop {
        println!("\n╔════════════════════════════════════════════════════════════════════════════════════════╗");
        println!("║           INTERFAZ DE EVALUACIÓN DE RELACIÓN — REDES NEURONALES DE GRAFOS              ║");
        println!("╚════════════════════════════════════════════════════════════════════════════════════════╝");
        println!("  1) Elegir una neurona/topología (mejor evaluada en Estadísticas) y evaluar TU relación");
        println!("  2) Evaluar TU relación comparando el Top 5 de Estadísticas (consenso)");
        println!("  3) Ver ejemplos de demostración (alta afinidad vs alta fricción)");
        println!("  0) Salir");

        let opcion_menu = match leer_opcion_menu("Selecciona una opción", 0, 3) {
            Some(op) => {
                interaccion_iniciada = true;
                op
            }
            None => return interaccion_iniciada,
        };

        match opcion_menu {
            0 => {
                println!("\nSaliendo de la interfaz de evaluación. ¡Hasta pronto!");
                return true;
            }
            3 => {
                mostrar_ejemplos_demostracion(predictor, Some(&disponibles[0]));
                continue;
            }
            1 | 2 => {
                let mut modo = if opcion_menu == 2 {
                    ModoEvaluacion::ConsensoTop5
                } else {
                    match seleccionar_neurona_estadisticas(&disponibles, stats) {
                        Some(m) => m,
                        None => continue,
                    }
                };

                // Si ya existe una pareja capturada, preguntamos si reutilizarla o llenar cuestionario nuevo
                let pareja = if pareja_actual.is_some() {
                    println!("\n¿Qué datos de pareja deseas evaluar?");
                    println!("  1) Usar los datos de pareja que ya ingresaste");
                    println!("  2) Llenar un cuestionario nuevo (1, 2, 3, 4...)");
                    println!("  0) Volver al menú principal");
                    match leer_opcion_menu("Selecciona una opción", 0, 2) {
                        Some(1) => pareja_actual.clone().unwrap(),
                        Some(2) => match leer_pareja_cuestionario_numerico() {
                            Some(p) => {
                                pareja_actual = Some(p.clone());
                                p
                            }
                            None => return true,
                        },
                        Some(0) => continue,
                        _ => return true,
                    }
                } else {
                    match leer_pareja_cuestionario_numerico() {
                        Some(p) => {
                            pareja_actual = Some(p.clone());
                            p
                        }
                        None => return true,
                    }
                };

                // Ciclo de resultados y re-evaluación rápida con otras neuronas
                let mut pareja_en_uso = pareja;
                loop {
                    match modo {
                        ModoEvaluacion::UnaNeurona(cand, perfil) => {
                            predictor.mostrar_diagnostico_con(
                                "TU RELACIÓN",
                                cand,
                                Some(perfil),
                                &pareja_en_uso,
                            );
                        }
                        ModoEvaluacion::ConsensoTop5 => {
                            let lim = disponibles.len().min(5);
                            predictor.mostrar_comparativa_top(
                                "TU RELACIÓN",
                                &pareja_en_uso,
                                &disponibles[..lim],
                            );
                        }
                    }

                    println!("\n--- ¿Qué deseas hacer ahora? ---");
                    println!("  1) Evaluar esta MISMA pareja con OTRA neurona de Estadísticas");
                    println!("  2) Comparar esta MISMA pareja en el Top 5 de Estadísticas (consenso)");
                    println!("  3) Llenar un NUEVO cuestionario con la misma selección de neurona");
                    println!("  4) Volver al menú principal");
                    println!("  0) Salir");

                    match leer_opcion_menu("Selecciona una opción", 0, 4) {
                        Some(1) => {
                            if let Some(nuevo_modo) =
                                seleccionar_neurona_estadisticas(&disponibles, stats)
                            {
                                modo = nuevo_modo;
                            }
                        }
                        Some(2) => {
                            modo = ModoEvaluacion::ConsensoTop5;
                        }
                        Some(3) => match leer_pareja_cuestionario_numerico() {
                            Some(nueva) => {
                                pareja_actual = Some(nueva.clone());
                                pareja_en_uso = nueva;
                            }
                            None => return true,
                        },
                        Some(4) => break,
                        Some(0) | None => {
                            println!("\nSaliendo de la interfaz de evaluación. ¡Hasta pronto!");
                            return true;
                        }
                        _ => break,
                    }
                }
            }
            _ => {}
        }
    }
}

/// Muestra el ranking de mejores neuronas/topologías de `Estadisticas` y permite elegir por número `1, 2, 3, 4...`.
fn seleccionar_neurona_estadisticas<'a>(
    disponibles: &[(&'a EvaluacionGrafoCupid, &'a PerfilTopologia)],
    stats: &Estadisticas,
) -> Option<ModoEvaluacion<'a>> {
    let mut mostrar_todas = disponibles.len() <= 10;

    loop {
        let cantidad = if mostrar_todas {
            disponibles.len()
        } else {
            disponibles.len().min(10)
        };

        println!("\n╔══════════════════════════════════════════════════════════════════════════════════════════════╗");
        println!(
            "║  ELIGE QUÉ NEURONA / TOPOLOGÍA USAR (Top {} mejor evaluadas en Estadísticas)                 ║",
            cantidad
        );
        println!("╚══════════════════════════════════════════════════════════════════════════════════════════════╝");

        for (i, &(cand, perfil)) in disponibles.iter().take(cantidad).enumerate() {
            let insignias = stats.insignias_topologia(&perfil.origen_archivo, perfil.indice_en_archivo);
            let texto_insignias = if insignias.is_empty() {
                perfil.mejor_provecho.clone()
            } else {
                insignias.join(" · ")
            };
            println!(
                "  {:>2}) {:<22} #{:<4} | Glob:{:>5.1} | Cupid:{:>5.2}% | Mem:{:>4.2} | XOR:{:>4.0}% | V={:<3} E={:<4} | {}",
                i + 1,
                truncar_simple(&perfil.origen_archivo, 22),
                perfil.indice_en_archivo,
                perfil.puntaje_global,
                cand.exactitud_val * 100.0,
                perfil.capacidad_memoria,
                perfil.exactitud_xor_temporal * 100.0,
                perfil.num_neuronas,
                perfil.num_aristas,
                texto_insignias
            );
        }

        let op_consenso = cantidad + 1;
        println!(
            "  {:>2}) Comparar el Top {} simultáneamente (consenso de las mejores redes)",
            op_consenso,
            disponibles.len().min(5)
        );

        let max_op = if !mostrar_todas && disponibles.len() > cantidad {
            let op_ver_todas = cantidad + 2;
            println!(
                "  {:>2}) Ver todas las {} topologías evaluadas en Estadísticas",
                op_ver_todas,
                disponibles.len()
            );
            op_ver_todas
        } else {
            op_consenso
        };
        println!("   0) Volver");

        let eleccion = leer_opcion_menu("Elige el número de neurona/topología", 0, max_op)?;
        if eleccion == 0 {
            return None;
        }
        if eleccion <= cantidad {
            let (cand, perfil) = disponibles[eleccion - 1];
            println!(
                "\n  ✓ Neurona seleccionada: {} #{} (Global: {:.1}/100 | Cupid Acc: {:.2}% | {})",
                perfil.origen_archivo,
                perfil.indice_en_archivo,
                perfil.puntaje_global,
                cand.exactitud_val * 100.0,
                perfil.tipo_topologia
            );
            return Some(ModoEvaluacion::UnaNeurona(cand, perfil));
        }
        if eleccion == op_consenso {
            return Some(ModoEvaluacion::ConsensoTop5);
        }
        mostrar_todas = true;
    }
}

/// Permite al usuario ingresar los datos de su propia relación usando exclusivamente opciones `1, 2, 3, 4...`.
pub fn leer_pareja_interactiva() -> Option<ParejaCupid> {
    println!("\n¿Deseas evaluar TU propia relación ahora?");
    println!("  1) Sí, responder el cuestionario");
    println!("  2) No, continuar en modo demostración");

    match leer_opcion_menu("Selecciona una opción", 1, 2)? {
        1 => leer_pareja_cuestionario_numerico(),
        _ => None,
    }
}

/// Cuestionario completo de pareja 100% por selección numérica (`1, 2, 3, 4...`).
pub fn leer_pareja_cuestionario_numerico() -> Option<ParejaCupid> {
    println!("\n================================================================================");
    println!("  CUESTIONARIO DE RELACIÓN (responde eligiendo solo el número 1, 2, 3, 4...)");
    println!("================================================================================");

    let persona_a = leer_perfil_numerico("TU PERFIL (Persona A)")?;
    let persona_b = leer_perfil_numerico("PERFIL DE TU PAREJA (Persona B)")?;

    Some(ParejaCupid {
        persona_a,
        persona_b,
    })
}

fn leer_perfil_numerico(titulo: &str) -> Option<PerfilPersona> {
    println!("\n──────────────────────── {} ────────────────────────", titulo);

    let idx_edad = elegir_de_lista(
        "1/13 · Rango de edad",
        &OPCIONES_EDAD.map(|(etq, _)| etq),
    )?;
    let edad = OPCIONES_EDAD[idx_edad].1;

    let idx_edu = elegir_de_lista(
        "2/13 · Nivel educativo",
        &OPCIONES_EDUCACION.map(|(etq, _)| etq),
    )?;
    let educacion = OPCIONES_EDUCACION[idx_edu].1;

    let idx_ubi = elegir_de_lista(
        "3/13 · Ubicación / Entorno donde vive",
        &OPCIONES_UBICACION.map(|(etq, _)| etq),
    )?;
    let ubicacion = OPCIONES_UBICACION[idx_ubi].1.to_string();

    let idx_car = elegir_de_lista(
        "4/13 · Campo profesional / Carrera",
        &OPCIONES_CARRERA.map(|(etq, _)| etq),
    )?;
    let campo_carrera = OPCIONES_CARRERA[idx_car].1.to_string();

    let ambicion_carrera = elegir_escala_5(
        "5/13 · Ambición profesional",
        [
            "Muy baja (prioriza tranquilidad sobre carrera)",
            "Baja",
            "Moderada / Equilibrada",
            "Alta",
            "Muy alta (muy enfocado/a en metas profesionales)",
        ],
    )?;

    let apertura = elegir_escala_5(
        "6/13 · Apertura a nuevas experiencias",
        [
            "Muy tradicional / Rutinario/a",
            "Algo reservado/a con lo nuevo",
            "Equilibrado/a",
            "Curioso/a y abierto/a",
            "Muy aventurero/a y creativo/a",
        ],
    )?;

    let extraversion = elegir_escala_5(
        "7/13 · Nivel de extraversión",
        [
            "Muy introvertido/a",
            "Más introvertido/a",
            "Ambivertido/a (intermedio)",
            "Sociable / Extrovertido/a",
            "Muy extrovertido/a",
        ],
    )?;

    let amabilidad = elegir_escala_5(
        "8/13 · Amabilidad y empatía",
        [
            "Muy directo/a o competitivo/a",
            "Algo reservado/a en el trato",
            "Equilibrado/a",
            "Amable y cooperativo/a",
            "Muy empático/a y cálido/a",
        ],
    )?;

    let responsabilidad = elegir_escala_5(
        "9/13 · Responsabilidad y organización",
        [
            "Muy relajado/a / Improvisado/a",
            "Flexible con planes",
            "Equilibrado/a",
            "Organizado/a y cumplidor/a",
            "Muy disciplinado/a y metódico/a",
        ],
    )?;

    let cronotipo = elegir_escala_5(
        "10/13 · Cronotipo (horario de mayor energía)",
        [
            "Muy madrugador/a (se levanta temprano)",
            "Prefiere las mañanas",
            "Intermedio",
            "Prefiere las tardes / noches",
            "Muy nocturno/a (búho)",
        ],
    )?;

    let espontaneidad = elegir_escala_5(
        "11/13 · Espontaneidad",
        [
            "Prefiere todo muy planificado",
            "Prefiere planificar con anticipación",
            "Equilibrado entre plan e improvisación",
            "Espontáneo/a",
            "Muy espontáneo/a e impulsivo/a",
        ],
    )?;

    let idx_amor = elegir_de_lista(
        "12/13 · Lenguaje del amor principal",
        &OPCIONES_LENGUAJE_AMOR.map(|(etq, _)| etq),
    )?;
    let lenguaje_amor = OPCIONES_LENGUAJE_AMOR[idx_amor].1.to_string();

    let expresividad_emocional = elegir_escala_5(
        "13/13 · Expresividad emocional",
        [
            "Muy reservado/a con sus emociones",
            "Poco expresivo/a",
            "Moderadamente expresivo/a",
            "Expresivo/a y abierto/a",
            "Muy expresivo/a emocionalmente",
        ],
    )?;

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

fn elegir_de_lista(titulo: &str, opciones: &[&str]) -> Option<usize> {
    println!("\n  [{}]", titulo);
    for (i, etiqueta) in opciones.iter().enumerate() {
        println!("    {}) {}", i + 1, etiqueta);
    }
    let elegida = leer_opcion_menu("  Elige una opción", 1, opciones.len())?;
    Some(elegida - 1)
}

fn elegir_escala_5(titulo: &str, etiquetas: [&str; 5]) -> Option<f64> {
    let idx = elegir_de_lista(titulo, &etiquetas)?;
    Some(VALORES_ESCALA_5[idx])
}

/// Lee un número entero en el rango `[min, max]` reintentando ante entradas inválidas.
/// Devuelve `None` únicamente si `stdin` llega a EOF (ejecución no interactiva).
fn leer_opcion_menu(prompt: &str, min: usize, max: usize) -> Option<usize> {
    loop {
        print!("{} [{}-{}]: ", prompt, min, max);
        let _ = io::stdout().flush();

        let mut linea = String::new();
        match io::stdin().read_line(&mut linea) {
            Ok(0) | Err(_) => return None,
            Ok(_) => {}
        }

        let trimmed = linea.trim();
        if let Ok(num) = trimmed.parse::<usize>()
            && (min..=max).contains(&num)
        {
            return Some(num);
        }

        println!(
            "  ⚠ Opción inválida ('{}'). Por favor ingresa un número entre {} y {}.",
            trimmed, min, max
        );
    }
}

/// Muestra dos parejas de demostración (alta afinidad vs alta fricción) usando la mejor red.
pub fn mostrar_ejemplos_demostracion(
    predictor: &PredictorRelacionCupid,
    top_estadisticas: Option<&(&EvaluacionGrafoCupid, &PerfilTopologia)>,
) {
    let ejemplo_buen_camino = ParejaCupid {
        persona_a: PerfilPersona {
            edad: 25.0,
            educacion: 3,
            ubicacion: "Urban".to_string(),
            campo_carrera: "Tech".to_string(),
            ambicion_carrera: 0.72,
            apertura: 0.70,
            extraversion: 0.65,
            amabilidad: 0.80,
            responsabilidad: 0.78,
            cronotipo: 0.45,
            espontaneidad: 0.68,
            lenguaje_amor: "Quality Time".to_string(),
            expresividad_emocional: 0.76,
        },
        persona_b: PerfilPersona {
            edad: 26.0,
            educacion: 3,
            ubicacion: "Urban".to_string(),
            campo_carrera: "Tech".to_string(),
            ambicion_carrera: 0.70,
            apertura: 0.68,
            extraversion: 0.60,
            amabilidad: 0.82,
            responsabilidad: 0.75,
            cronotipo: 0.50,
            espontaneidad: 0.64,
            lenguaje_amor: "Quality Time".to_string(),
            expresividad_emocional: 0.74,
        },
    };

    let ejemplo_riesgo = ParejaCupid {
        persona_a: PerfilPersona {
            edad: 22.0,
            educacion: 1,
            ubicacion: "Rural".to_string(),
            campo_carrera: "Creative Arts".to_string(),
            ambicion_carrera: 0.15,
            apertura: 0.25,
            extraversion: 0.90,
            amabilidad: 0.25,
            responsabilidad: 0.20,
            cronotipo: 0.90,
            espontaneidad: 0.92,
            lenguaje_amor: "Physical Touch".to_string(),
            expresividad_emocional: 0.90,
        },
        persona_b: PerfilPersona {
            edad: 46.0,
            educacion: 5,
            ubicacion: "Urban".to_string(),
            campo_carrera: "Law".to_string(),
            ambicion_carrera: 0.92,
            apertura: 0.85,
            extraversion: 0.15,
            amabilidad: 0.85,
            responsabilidad: 0.92,
            cronotipo: 0.10,
            espontaneidad: 0.15,
            lenguaje_amor: "Receiving Gifts".to_string(),
            expresividad_emocional: 0.18,
        },
    };

    if let Some(&(cand, perfil)) = top_estadisticas {
        predictor.mostrar_diagnostico_con(
            "Ejemplo A (alta afinidad)",
            cand,
            Some(perfil),
            &ejemplo_buen_camino,
        );
        predictor.mostrar_diagnostico_con(
            "Ejemplo B (alta fricción)",
            cand,
            Some(perfil),
            &ejemplo_riesgo,
        );
    } else {
        predictor.mostrar_diagnostico("Ejemplo A (alta afinidad)", &ejemplo_buen_camino);
        predictor.mostrar_diagnostico("Ejemplo B (alta fricción)", &ejemplo_riesgo);
    }
}

fn normalizar_ubicacion(ubicacion: &str) -> &'static str {
    let t = ubicacion.trim().to_ascii_lowercase();
    if t.starts_with("rural") {
        "rural"
    } else if t.starts_with("suburb") {
        "suburban"
    } else {
        "urban"
    }
}

fn valor_ubicacion(ubicacion: &str) -> f64 {
    match normalizar_ubicacion(ubicacion) {
        "rural" => 0.0,
        "suburban" => 0.5,
        _ => 1.0,
    }
}

fn barra_compatibilidad(fraccion: f64) -> String {
    let llenos = (fraccion.clamp(0.0, 1.0) * 20.0).round() as usize;
    format!("[{}{}]", "█".repeat(llenos), "░".repeat(20 - llenos))
}

fn truncar_simple(texto: &str, max_chars: usize) -> String {
    if texto.chars().count() > max_chars && max_chars >= 2 {
        let pref: String = texto.chars().take(max_chars - 2).collect();
        format!("{}..", pref)
    } else {
        texto.to_string()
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

        // Evaluar explícitamente con cualquier candidato elegido (no solo el ganador)
        let otro = predictor
            .buscar_candidato("CicloC5.g6", 1)
            .expect("Debe encontrar CicloC5.g6 #1");
        let diag_otro = predictor.evaluar_relacion_con(otro, &pareja_afin);
        assert!(diag_otro.va_por_buen_camino);
    }

    #[test]
    fn normalizacion_ubicacion_y_rangos_pareja() {
        let pareja = ParejaCupid {
            persona_a: PerfilPersona {
                edad: 25.0,
                educacion: 3,
                ubicacion: "Urbana".to_string(),
                campo_carrera: "Tech".to_string(),
                ambicion_carrera: 1.5, // fuera de rango -> debe acotarse a 1.0
                apertura: 0.5,
                extraversion: 0.5,
                amabilidad: 0.5,
                responsabilidad: 0.5,
                cronotipo: 0.5,
                espontaneidad: 0.5,
                lenguaje_amor: "Quality Time".to_string(),
                expresividad_emocional: 0.5,
            },
            persona_b: PerfilPersona {
                edad: 25.0,
                educacion: 3,
                ubicacion: "Urban".to_string(),
                campo_carrera: "tech".to_string(),
                ambicion_carrera: 1.0,
                apertura: 0.5,
                extraversion: 0.5,
                amabilidad: 0.5,
                responsabilidad: 0.5,
                cronotipo: 0.5,
                espontaneidad: 0.5,
                lenguaje_amor: "quality time".to_string(),
                expresividad_emocional: 0.5,
            },
        };
        let v = pareja.a_vector_caracteristicas();
        assert_eq!(v[2], 1.0); // Urbana == Urban
        assert_eq!(v[3], 0.0); // distancia de entorno = 0
        assert_eq!(v[4], 1.0); // misma carrera insensible a mayúsculas
        assert_eq!(v[5], 1.0); // mismo lenguaje del amor
        assert_eq!(v[6], 0.0); // 1.5 acotado a 1.0 -> diff 0.0
    }
}
