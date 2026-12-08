use crate::Colas::Cola;
use crate::Graph6::{
    CABECERA_GRAPH6, DatosGraph6, ErrorGraph6, decodificar_graph6, decodificar_lista_graph6,
};
use crate::Neurona::{FuncionActivacion, Neurona};
use crate::Pilas::Pila;
use crate::Vertice::Vertice;
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Lines};
use std::path::Path;
use std::time::{Duration, Instant};

type ConexionesEntrada = (Vec<usize>, Vec<f64>, Vec<f64>);
type PasoHistorialRnn = (Vec<Vec<f64>>, Vec<f64>, Vec<f64>);
type PasoHistorialMetricas = (Vec<Vec<f64>>, Vec<f64>);

/// Punto muestreado de la evolución de pérdida de información a lo largo del tiempo.
#[derive(Debug, Clone)]
pub struct PuntoTemporalPerdida {
    pub tiempo_ms: f64,
    pub pasos: usize,
    pub mse: f64,
    pub energia_media: f64,
}

/// Métricas estructuradas devueltas por una ejecución RNN silenciosa sobre un `Grafo<Neurona>`.
#[derive(Debug, Clone)]
pub struct MetricasRnn {
    pub pasos_totales: usize,
    pub ventanas_bptt: usize,
    pub duracion_real: Duration,
    pub mse_inicial: f64,
    pub mse_final: f64,
    pub energia_media_inicial: f64,
    pub energia_media_final: f64,
    pub perdida_energia_media: f64,
    pub curva_temporal: Vec<PuntoTemporalPerdida>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Arista<T> {
    pub destino: T,           // La neurona a la que apunta (ej. N2)
    pub peso_topologico: f64, // El peso basado en ciclos, Bondy-Chvátal, etc.
}

impl<T> Arista<T> {
    pub fn new(destino: T, peso_inicial: f64) -> Self {
        Arista {
            destino,
            peso_topologico: peso_inicial,
        }
    }
}

pub struct Grafo<T> {
    pub vertices: Vec<Vertice<T>>,
    pub num_vertices: u32,
}

impl<T> Grafo<T> {
    pub fn new() -> Self {
        Grafo {
            vertices: Vec::new(),
            num_vertices: 0,
        }
    }

    pub fn add_vertice(&mut self, dato: T) {
        let nuevo_vertice = Vertice::new(dato);
        self.vertices.push(nuevo_vertice);
        self.num_vertices += 1;
    }

    // MODIFICACIÓN: Ahora recibe el `peso_topologico` al crear la conexión
    pub fn add_arista(&mut self, origen: T, destino: T, peso_topologico: f64)
    where
        T: PartialEq,
    {
        if !self.vertices.iter().any(|v| v.dato == destino) {
            println!("No existe el vertice destino");
            return;
        }

        let mut encontrado = false;

        for vertice in &mut self.vertices {
            if vertice.dato == origen {
                // Evitamos insertar aristas duplicadas hacia el mismo destino
                let mut ya_existe = false;
                let mut aux = vertice.vecinos.p.clone();
                while let Some(nodo) = aux {
                    if nodo.borrow().d.destino == destino {
                        ya_existe = true;
                        break;
                    }
                    aux = nodo.borrow().get_s();
                }

                if !ya_existe {
                    let nueva_arista = Arista::new(destino, peso_topologico);
                    vertice.insertar_vecino(nueva_arista);
                }
                encontrado = true;
                break;
            }
        }

        if !encontrado {
            println!("No existe el vertice origen");
        }
    }

    // NUEVO MÉTODO: Conecta dos vértices en ambos sentidos (grafo no dirigido)
    pub fn add_arista_no_dirigida(&mut self, v1: T, v2: T, peso_topologico: f64)
    where
        T: PartialEq + Clone,
    {
        self.add_arista(v1.clone(), v2.clone(), peso_topologico);
        self.add_arista(v2, v1, peso_topologico);
    }

    pub fn mostrar_por_dfs(&self)
    where
        T: PartialEq + Clone + std::fmt::Debug,
    {
        if self.vertices.is_empty() {
            println!("El grafo está vacío.");
            return;
        }

        let inicio = self.vertices[0].dato.clone();
        let mut pila = Pila::new();
        let mut visitados: Vec<T> = Vec::new();

        pila.add(inicio);
        print!("DFS: ");

        while !pila.es_vacia() {
            if let Some(dato_actual) = pila.pop()
                && !visitados.contains(&dato_actual)
            {
                visitados.push(dato_actual.clone());
                print!("[{:?}] -> ", dato_actual);

                for vertice_grafo in &self.vertices {
                    if vertice_grafo.dato == dato_actual {
                        let mut aux_vecino = vertice_grafo.vecinos.p.clone();

                        while let Some(nodo_vecino) = aux_vecino {
                            // MODIFICACIÓN: Extraemos el destino desde la Arista
                            let arista = nodo_vecino.borrow().d.clone();
                            let dato_vecino = arista.destino;

                            if !visitados.contains(&dato_vecino) {
                                pila.add(dato_vecino);
                            }

                            let sig = nodo_vecino.borrow().get_s();
                            aux_vecino = sig;
                        }
                        break;
                    }
                }
            }
        }
        println!("Fin");
    }

    pub fn mostrar_por_bfs(&self)
    where
        T: PartialEq + Clone + std::fmt::Debug,
    {
        if self.vertices.is_empty() {
            println!("El grafo está vacío.");
            return;
        }

        let inicio = self.vertices[0].dato.clone();
        let mut cola = Cola::new();
        let mut visitados: Vec<T> = Vec::new();

        visitados.push(inicio.clone());
        cola.add(inicio);
        print!("BFS: ");

        while !cola.es_vacia() {
            if let Some(dato_actual) = cola.pop() {
                print!("[{:?}] -> ", dato_actual);

                for vertice_grafo in &self.vertices {
                    if vertice_grafo.dato == dato_actual {
                        let mut aux_vecino = vertice_grafo.vecinos.p.clone();

                        while let Some(nodo_vecino) = aux_vecino {
                            // MODIFICACIÓN: Extraemos el destino desde la Arista
                            let arista = nodo_vecino.borrow().d.clone();
                            let dato_vecino = arista.destino;

                            if !visitados.contains(&dato_vecino) {
                                visitados.push(dato_vecino.clone());
                                cola.add(dato_vecino);
                            }

                            let sig = nodo_vecino.borrow().get_s();
                            aux_vecino = sig;
                        }
                        break;
                    }
                }
            }
        }
        println!("Fin");
    }

    pub fn son_adyacentes(&self, origen: T, destino: T)
    where
        T: PartialEq + Clone + std::fmt::Debug,
    {
        for vertice_grafo in &self.vertices {
            if vertice_grafo.dato == origen {
                let mut aux_vecino = vertice_grafo.vecinos.p.clone();
                while let Some(nodo_vecino) = aux_vecino {
                    // MODIFICACIÓN: Comparamos con el destino de la Arista
                    let arista = nodo_vecino.borrow().d.clone();
                    if arista.destino == destino {
                        println!(
                            "Los vertices {:?} y {:?} si son adyacentes (Peso Topológico: {})",
                            origen, destino, arista.peso_topologico
                        );
                        return;
                    }
                    let sig = nodo_vecino.borrow().get_s();
                    aux_vecino = sig;
                }
                break;
            }
        }
        println!(
            "Los vertices {:?} y {:?} no son adyacentes",
            origen, destino
        );
    }

    pub fn obtener_vertice(&self, dato: T) -> Option<&Vertice<T>>
    where
        T: PartialEq,
    {
        for vertice_grafo in &self.vertices {
            if vertice_grafo.dato == dato {
                return Some(vertice_grafo);
            }
        }
        println!("No existe el vertice");
        None
    }

    pub fn mostrar_grafo(&self)
    where
        T: std::fmt::Debug,
    {
        println!("--- Estructura del Grafo ---");
        if self.vertices.is_empty() {
            println!("El grafo está vacío.");
            return;
        }

        for vertice in &self.vertices {
            print!("[{:?}] -> ", vertice.dato);

            let mut aux_vecino = vertice.vecinos.p.clone();
            while let Some(nodo_vecino) = aux_vecino {
                let arista = &nodo_vecino.borrow().d;
                // MODIFICACIÓN: Imprimimos visualmente el Destino y el Peso de la conexión
                print!("[{:?} | w: {}] -> ", arista.destino, arista.peso_topologico);

                let sig = nodo_vecino.borrow().get_s();
                aux_vecino = sig;
            }
            println!("None");
        }
        println!("----------------------------");
    }

    /// Devuelve el grado (número de aristas salientes/vecinos) del vértice en `indice`.
    pub fn grado_vertice(&self, indice: usize) -> Option<u32> {
        self.vertices.get(indice).map(|v| v.vecinos.nelement())
    }

    /// Cuenta las aristas no dirigidas del grafo (asumiendo adyacencias simétricas).
    pub fn num_aristas_no_dirigidas(&self) -> usize {
        let total_dirigidas: usize = self
            .vertices
            .iter()
            .map(|v| v.vecinos.nelement() as usize)
            .sum();
        total_dirigidas / 2
    }
}

impl<T> Default for Grafo<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl Grafo<Neurona> {
    /// Construye un `Grafo<Neurona>` a partir de una cadena en formato **graph6** (`.g6`).
    ///
    /// Cada vértice `i` se instancia como `Neurona::new("N{i}", 1.0)` y cada arista
    /// no dirigida del grafo decodificado se inicializa con `peso_topologico = 1.0`.
    pub fn desde_graph6(codigo: &str) -> Result<Self, ErrorGraph6> {
        Self::desde_graph6_con_pesos(codigo, 1.0, 1.0)
    }

    /// Construye un `Grafo<Neurona>` desde una cadena **graph6**, definiendo el
    /// `peso_inherente` inicial de cada neurona y el `peso_topologico` inicial de cada arista.
    pub fn desde_graph6_con_pesos(
        codigo: &str,
        peso_inherente: f64,
        peso_topologico: f64,
    ) -> Result<Self, ErrorGraph6> {
        Self::desde_graph6_con_config(
            codigo,
            |i| Neurona::new(&format!("N{}", i), peso_inherente),
            peso_topologico,
        )
    }

    /// Construye un `Grafo<Neurona>` desde una cadena **graph6** usando un generador
    /// personalizado `crear_neurona(indice)` para inicializar cada nodo neuronal.
    pub fn desde_graph6_con_config<F>(
        codigo: &str,
        crear_neurona: F,
        peso_topologico: f64,
    ) -> Result<Self, ErrorGraph6>
    where
        F: FnMut(usize) -> Neurona,
    {
        let datos = decodificar_graph6(codigo)?;
        Ok(Self::desde_datos_graph6(&datos, crear_neurona, peso_topologico))
    }

    /// Decodifica una lista multilínea de grafos en formato **graph6** (por ejemplo,
    /// un conjunto de benchmarks embebido o leído en memoria) en `Vec<Grafo<Neurona>>`.
    pub fn cargar_benchmark_graph6(contenido: &str) -> Result<Vec<Self>, ErrorGraph6> {
        Self::cargar_benchmark_graph6_con_pesos(contenido, 1.0, 1.0)
    }

    /// Decodifica una lista multilínea de grafos **graph6** con pesos iniciales personalizados.
    pub fn cargar_benchmark_graph6_con_pesos(
        contenido: &str,
        peso_inherente: f64,
        peso_topologico: f64,
    ) -> Result<Vec<Self>, ErrorGraph6> {
        let lista = decodificar_lista_graph6(contenido)?;
        Ok(lista
            .iter()
            .map(|datos| {
                Self::desde_datos_graph6(
                    datos,
                    |i| Neurona::new(&format!("N{}", i), peso_inherente),
                    peso_topologico,
                )
            })
            .collect())
    }

    /// Lee un archivo `.g6` desde disco y devuelve todos los grafos de benchmark como `Grafo<Neurona>`.
    pub fn desde_archivo_graph6<P: AsRef<Path>>(ruta: P) -> Result<Vec<Self>, ErrorGraph6> {
        Self::desde_archivo_graph6_con_pesos(ruta, 1.0, 1.0)
    }

    /// Lee un archivo `.g6` desde disco aplicando `peso_inherente` y `peso_topologico` iniciales.
    pub fn desde_archivo_graph6_con_pesos<P: AsRef<Path>>(
        ruta: P,
        peso_inherente: f64,
        peso_topologico: f64,
    ) -> Result<Vec<Self>, ErrorGraph6> {
        let contenido =
            fs::read_to_string(ruta).map_err(|e| ErrorGraph6::ErrorIo(e.to_string()))?;
        Self::cargar_benchmark_graph6_con_pesos(&contenido, peso_inherente, peso_topologico)
    }

    /// Abre un archivo `.g6` en modo streaming para recorrer los grafos de uno en uno
    /// como `Grafo<Neurona>` sin cargar toda la base de datos en memoria a la vez.
    pub fn iterar_archivo_graph6<P: AsRef<Path>>(
        ruta: P,
    ) -> Result<IteradorArchivoGraph6, ErrorGraph6> {
        Self::iterar_archivo_graph6_con_pesos(ruta, 1.0, 1.0)
    }

    /// Igual que `iterar_archivo_graph6`, permitiendo fijar `peso_inherente` y `peso_topologico`.
    pub fn iterar_archivo_graph6_con_pesos<P: AsRef<Path>>(
        ruta: P,
        peso_inherente: f64,
        peso_topologico: f64,
    ) -> Result<IteradorArchivoGraph6, ErrorGraph6> {
        let archivo = File::open(ruta).map_err(|e| ErrorGraph6::ErrorIo(e.to_string()))?;
        Ok(IteradorArchivoGraph6 {
            lineas: BufReader::new(archivo).lines(),
            numero_linea: 0,
            peso_inherente,
            peso_topologico,
        })
    }

    fn desde_datos_graph6<F>(
        datos: &DatosGraph6,
        mut crear_neurona: F,
        peso_topologico: f64,
    ) -> Self
    where
        F: FnMut(usize) -> Neurona,
    {
        let n = datos.num_vertices;
        let mut grafo = Grafo {
            vertices: Vec::with_capacity(n),
            num_vertices: n as u32,
        };

        let mut neuronas = Vec::with_capacity(n);
        for i in 0..n {
            let neurona = crear_neurona(i);
            grafo.vertices.push(Vertice::new(neurona.clone()));
            neuronas.push(neurona);
        }

        // Cada par (u, v) del triángulo superior de graph6 es único (u < v),
        // por lo que insertamos ambos sentidos directamente en O(1).
        for &(u, v) in &datos.aristas {
            grafo.vertices[u].insertar_vecino(Arista::new(neuronas[v].clone(), peso_topologico));
            grafo.vertices[v].insertar_vecino(Arista::new(neuronas[u].clone(), peso_topologico));
        }

        grafo
    }
    /// Ejecuta una propagación neuronal completa a través de la topología del grafo
    /// a partir de `id_origen` (propagación de energía hacia adelante por niveles BFS
    /// + retropropagación para ajustar pesos topológicos e inherentes).
    ///
    /// Por cada neurona visitada imprime cuánta energía gana o pierde y cuánto peso
    /// (inherente y topológico en sus aristas) gana o pierde.
    pub fn propagacion_neuronal(
        &mut self,
        id_origen: &str,
        energia_inicial: f64,
        objetivo_esperado: f64,
        tasa_aprendizaje: f64,
        funcion: FuncionActivacion,
    ) {
        let idx_origen = match self.vertices.iter().position(|v| v.dato.id == id_origen) {
            Some(i) => i,
            None => {
                println!("No existe la neurona origen '{}'", id_origen);
                return;
            }
        };

        let n = self.vertices.len();
        let mut distancias: Vec<Option<usize>> = vec![None; n];
        let mut orden_bfs: Vec<usize> = Vec::with_capacity(n);
        let mut cola: Cola<usize> = Cola::new();

        distancias[idx_origen] = Some(0);
        cola.add(idx_origen);

        // 1. Recorrido BFS para obtener los niveles topológicos desde la neurona origen
        while !cola.es_vacia() {
            if let Some(u) = cola.pop() {
                orden_bfs.push(u);
                let dist_u = distancias[u].unwrap();

                let mut aux = self.vertices[u].vecinos.p.clone();
                while let Some(nodo) = aux {
                    let destino_id = nodo.borrow().d.destino.id.clone();
                    if let Some(v) = self.vertices.iter().position(|vert| vert.dato.id == destino_id)
                        && distancias[v].is_none()
                    {
                        distancias[v] = Some(dist_u + 1);
                        cola.add(v);
                    }
                    let sig = nodo.borrow().get_s();
                    aux = sig;
                }
            }
        }

        // Guardamos las entradas y pesos usados en cada neurona para la fase de backpropagation
        // (indices_predecesores, valores_entrada, pesos_topologicos)
        let mut conexiones_entrada: Vec<ConexionesEntrada> =
            vec![(Vec::new(), Vec::new(), Vec::new()); n];

        println!("=== PROPAGACIÓN NEURONAL (Origen: {}) ===", id_origen);
        println!("--- Fase 1: Propagación de energía ---");

        let mut cambio_energia_total = 0.0;

        // 2. Fase hacia adelante: propagamos energía nivel por nivel según la topología
        for &u in &orden_bfs {
            let dist_u = distancias[u].unwrap();
            let id_u = self.vertices[u].dato.id.clone();

            if u == idx_origen {
                let energia_previa = self.vertices[u].dato.valor_actual;
                self.vertices[u].dato.set_valor(energia_inicial);
                let diff = energia_inicial - energia_previa;
                cambio_energia_total += diff;
                let estado = if diff > 0.0 {
                    "GANA energía"
                } else if diff < 0.0 {
                    "PIERDE energía"
                } else {
                    "MANTIENE energía"
                };
                println!(
                    "[Nivel {}] Neurona {} (Origen) | Previa: {:.4} -> Actual: {:.4} | {}: {:+.4}",
                    dist_u, id_u, energia_previa, energia_inicial, estado, diff
                );
                continue;
            }

            // Recolectamos señales de todos los predecesores en niveles anteriores (dist < dist_u)
            let mut preds = Vec::new();
            let mut entradas = Vec::new();
            let mut pesos = Vec::new();

            for (p_idx, vert_p) in self.vertices.iter().enumerate() {
                if let Some(dist_p) = distancias[p_idx]
                    && dist_p < dist_u
                {
                    let mut aux = vert_p.vecinos.p.clone();
                    while let Some(nodo) = aux {
                        let arista = nodo.borrow().d.clone();
                        if arista.destino.id == id_u {
                            preds.push(p_idx);
                            entradas.push(vert_p.dato.salida_ponderada());
                            pesos.push(arista.peso_topologico);
                            break;
                        }
                        let sig = nodo.borrow().get_s();
                        aux = sig;
                    }
                }
            }

            let energia_recibida: f64 = entradas
                .iter()
                .zip(pesos.iter())
                .map(|(e, w)| e * w)
                .sum();
            let energia_resultante =
                self.vertices[u]
                    .dato
                    .calcular_activacion_con(&entradas, &pesos, funcion);
            let diff_energia = energia_resultante - energia_recibida;
            cambio_energia_total += diff_energia;

            let estado_energia = if diff_energia > 0.0 {
                "GANA energía"
            } else if diff_energia < 0.0 {
                "PIERDE energía"
            } else {
                "MANTIENE energía"
            };

            println!(
                "[Nivel {}] Neurona {} (entradas topológicas: {}) | Recibida: {:.4} -> Final: {:.4} | {}: {:+.4}",
                dist_u,
                id_u,
                preds.len(),
                energia_recibida,
                energia_resultante,
                estado_energia,
                diff_energia
            );

            conexiones_entrada[u] = (preds, entradas, pesos);
        }

        // 3. Fase hacia atrás (Backpropagation): ajustamos pesos desde las neuronas más lejanas al origen
        println!("\n--- Fase 2: Retropropagación y cambio de pesos ---");

        let max_dist = orden_bfs
            .iter()
            .filter_map(|&u| distancias[u])
            .max()
            .unwrap_or(0);

        let mut errores_acumulados = vec![0.0; n];
        for &u in &orden_bfs {
            if distancias[u] == Some(max_dist) {
                errores_acumulados[u] = objetivo_esperado - self.vertices[u].dato.valor_actual;
            }
        }

        let mut cambio_peso_topologico_total = 0.0;

        for &u in orden_bfs.iter().rev() {
            let id_u = self.vertices[u].dato.id.clone();
            let error_u = errores_acumulados[u];
            let (preds, entradas, mut pesos_actualizados) = conexiones_entrada[u].clone();

            let peso_inh_antes = self.vertices[u].dato.peso_inherente;

            if preds.is_empty() {
                // Neurona origen (sin aristas de entrada en esta propagación)
                let delta = error_u * self.vertices[u].dato.derivada_activacion(funcion);
                let delta_peso_inh = tasa_aprendizaje * delta * self.vertices[u].dato.valor_actual;
                self.vertices[u]
                    .dato
                    .ajustar_peso_inherente(delta_peso_inh);
                let peso_inh_despues = self.vertices[u].dato.peso_inherente;

                let estado_inh = if delta_peso_inh > 0.0 {
                    "GANA peso"
                } else if delta_peso_inh < 0.0 {
                    "PIERDE peso"
                } else {
                    "SIN CAMBIO"
                };

                println!(
                    "Neurona {} (Origen | delta: {:+.4}) | Peso inherente: {:.4} -> {:.4} | {}: {:+.4}",
                    id_u, delta, peso_inh_antes, peso_inh_despues, estado_inh, delta_peso_inh
                );
                continue;
            }

            let pesos_antes = pesos_actualizados.clone();
            let res = self.vertices[u].dato.backprop(
                &entradas,
                &mut pesos_actualizados,
                error_u,
                tasa_aprendizaje,
                funcion,
            );

            // Ajustamos también el peso inherente de la neurona
            let delta_peso_inh = tasa_aprendizaje * res.delta * self.vertices[u].dato.valor_actual;
            self.vertices[u]
                .dato
                .ajustar_peso_inherente(delta_peso_inh);
            let peso_inh_despues = self.vertices[u].dato.peso_inherente;

            let estado_inh = if delta_peso_inh > 0.0 {
                "GANA peso"
            } else if delta_peso_inh < 0.0 {
                "PIERDE peso"
            } else {
                "SIN CAMBIO"
            };

            println!(
                "Neurona {} (error: {:+.4} | delta: {:+.4}) | Peso inherente: {:.4} -> {:.4} | {}: {:+.4}",
                id_u, res.error, res.delta, peso_inh_antes, peso_inh_despues, estado_inh, delta_peso_inh
            );

            // Actualizamos cada arista entrante en el grafo y propagamos el error al predecesor
            for (i, &p_idx) in preds.iter().enumerate() {
                let id_pred = self.vertices[p_idx].dato.id.clone();
                let peso_viejo = pesos_antes[i];
                let peso_nuevo = pesos_actualizados[i];
                let diff_peso = peso_nuevo - peso_viejo;
                cambio_peso_topologico_total += diff_peso;

                // Propagamos el error hacia el predecesor
                errores_acumulados[p_idx] += res.errores_para_entradas[i];

                // Guardamos el nuevo peso topológico en la arista p_idx -> u
                let mut aux = self.vertices[p_idx].vecinos.p.clone();
                while let Some(nodo) = aux {
                    if nodo.borrow().d.destino.id == id_u {
                        nodo.borrow_mut().d.peso_topologico = peso_nuevo;
                        break;
                    }
                    let sig = nodo.borrow().get_s();
                    aux = sig;
                }

                let estado_arista = if diff_peso > 0.0 {
                    "GANA peso"
                } else if diff_peso < 0.0 {
                    "PIERDE peso"
                } else {
                    "SIN CAMBIO"
                };

                println!(
                    "   Arista {} -> {} | Peso topológico: {:.4} -> {:.4} | {}: {:+.4}",
                    id_pred, id_u, peso_viejo, peso_nuevo, estado_arista, diff_peso
                );
            }
        }

        println!(
            "\n=== RESUMEN: {} neuronas recorridas | Balance energía: {:+.4} | Balance pesos topológicos: {:+.4} ===",
            orden_bfs.len(),
            cambio_energia_total,
            cambio_peso_topologico_total
        );
    }

    /// Ejecuta una Red Neuronal Recurrente (RNN) sobre la topología del grafo permitiendo
    /// ciclos reales (una neurona puede volver a alimentar a una neurona anterior) con
    /// retropropagación a través del tiempo (BPTT) durante un límite temporal (`duracion_limite`).
    ///
    /// Devuelve el número total de pasos temporales recurrentes ejecutados.
    pub fn propagacion_rnn(
        &mut self,
        id_origen: &str,
        energia_inicial: f64,
        objetivo_esperado: f64,
        tasa_aprendizaje: f64,
        funcion: FuncionActivacion,
        duracion_limite: Duration,
    ) -> usize {
        let idx_origen = match self.vertices.iter().position(|v| v.dato.id == id_origen) {
            Some(i) => i,
            None => {
                println!("No existe la neurona origen '{}'", id_origen);
                return 0;
            }
        };

        let n = self.vertices.len();
        if n == 0 {
            println!("El grafo está vacío.");
            return 0;
        }

        // Construimos la lista de entradas recurrentes para cada neurona (incluye ciclos)
        let mut entrantes: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut pesos_entrantes: Vec<Vec<f64>> = vec![Vec::new(); n];

        for (p_idx, vert_p) in self.vertices.iter().enumerate() {
            let mut aux = vert_p.vecinos.p.clone();
            while let Some(nodo) = aux {
                let arista = nodo.borrow().d.clone();
                if let Some(u_idx) = self
                    .vertices
                    .iter()
                    .position(|v| v.dato.id == arista.destino.id)
                {
                    entrantes[u_idx].push(p_idx);
                    pesos_entrantes[u_idx].push(arista.peso_topologico);
                }
                let sig = nodo.borrow().get_s();
                aux = sig;
            }
        }

        let pesos_iniciales = pesos_entrantes.clone();
        let pesos_inherentes_iniciales: Vec<f64> =
            self.vertices.iter().map(|v| v.dato.peso_inherente).collect();

        // Estímulo inicial en la neurona origen
        self.vertices[idx_origen].dato.set_valor(energia_inicial);

        const VENTANA_BPTT: usize = 5; // Longitud de ventana temporal (ciclo completo en Petersen)
        let inicio = Instant::now();
        let mut ultimo_reporte = Instant::now();
        let mut pasos_totales: usize = 0;
        let mut ventanas_ejecutadas: usize = 0;
        let mut mse_inicial: Option<f64> = None;
        let mut mse_actual: f64 = 0.0;
        let mut ultimas_energias_recibidas = vec![0.0; n];

        println!(
            "=== INICIANDO RNN CON CICLOS Y BPTT (Origen: {} | Límite: {:.2}s) ===",
            id_origen,
            duracion_limite.as_secs_f64()
        );

        while inicio.elapsed() < duracion_limite {
            // Historial de la ventana: (entradas_por_neurona, valores_activacion, energias_recibidas)
            let mut historial: Vec<PasoHistorialRnn> = Vec::with_capacity(VENTANA_BPTT);

            // 1. Propagación recurrente hacia adelante (permite que la señal vuelva a neuronas previas)
            for _ in 0..VENTANA_BPTT {
                if inicio.elapsed() >= duracion_limite {
                    break;
                }

                let salidas_previas: Vec<f64> = self
                    .vertices
                    .iter()
                    .map(|v| v.dato.salida_ponderada())
                    .collect();

                let mut entradas_paso: Vec<Vec<f64>> = Vec::with_capacity(n);
                let mut nuevos_valores: Vec<f64> = Vec::with_capacity(n);
                let mut energias_recibidas: Vec<f64> = Vec::with_capacity(n);

                for u in 0..n {
                    let entradas_u: Vec<f64> =
                        entrantes[u].iter().map(|&p| salidas_previas[p]).collect();

                    if entradas_u.is_empty() {
                        entradas_paso.push(Vec::new());
                        energias_recibidas.push(self.vertices[u].dato.valor_actual);
                        nuevos_valores.push(self.vertices[u].dato.valor_actual);
                    } else {
                        let energia_rec: f64 = entradas_u
                            .iter()
                            .zip(pesos_entrantes[u].iter())
                            .map(|(e, w)| e * w)
                            .sum();

                        // Evaluamos sin sobreescribir aún el estado del paso anterior
                        let mut copia_u = self.vertices[u].dato.clone();
                        let val_nuevo = copia_u.calcular_activacion_con(
                            &entradas_u,
                            &pesos_entrantes[u],
                            funcion,
                        );

                        entradas_paso.push(entradas_u);
                        energias_recibidas.push(energia_rec);
                        nuevos_valores.push(val_nuevo);
                    }
                }

                for u in 0..n {
                    self.vertices[u].dato.set_valor(nuevos_valores[u]);
                }

                ultimas_energias_recibidas = energias_recibidas.clone();
                historial.push((entradas_paso, nuevos_valores, energias_recibidas));
                pasos_totales += 1;
            }

            if historial.is_empty() {
                break;
            }

            // Calculamos MSE al final de la ventana temporal
            let (_, ref valores_finales_ventana, _) = historial[historial.len() - 1];
            mse_actual = valores_finales_ventana
                .iter()
                .map(|&y| {
                    let e = objetivo_esperado - y;
                    0.5 * e * e
                })
                .sum::<f64>()
                / n as f64;
            if mse_inicial.is_none() {
                mse_inicial = Some(mse_actual);
            }

            let pesos_antes_ventana = pesos_entrantes.clone();
            let inh_antes_ventana: Vec<f64> =
                self.vertices.iter().map(|v| v.dato.peso_inherente).collect();

            // 2. Retropropagación a través del tiempo (BPTT) recorriendo los ciclos en reversa
            let mut errores_futuros = vec![0.0; n];
            let ultimo_t = historial.len() - 1;

            for t in (0..historial.len()).rev() {
                let (ref entradas_t, ref valores_t, _) = historial[t];
                let mut errores_paso_anterior = vec![0.0; n];

                for u in 0..n {
                    if entradas_t[u].is_empty() {
                        continue;
                    }

                    let error_objetivo = if t == ultimo_t {
                        objetivo_esperado - valores_t[u]
                    } else {
                        0.0
                    };
                    let error_u = (error_objetivo + errores_futuros[u]).clamp(-5.0, 5.0);

                    self.vertices[u].dato.set_valor(valores_t[u]);
                    let res = self.vertices[u].dato.backprop(
                        &entradas_t[u],
                        &mut pesos_entrantes[u],
                        error_u,
                        tasa_aprendizaje,
                        funcion,
                    );

                    // Ajuste suave del peso inherente con recorte para estabilidad en ciclos largos
                    let delta_inh = (tasa_aprendizaje * res.delta * valores_t[u]).clamp(-0.05, 0.05);
                    self.vertices[u].dato.ajustar_peso_inherente(delta_inh);

                    // Propagamos el error de vuelta a las neuronas anteriores (incluyendo ciclos)
                    for (k, &p_idx) in entrantes[u].iter().enumerate() {
                        errores_paso_anterior[p_idx] += res.errores_para_entradas[k];
                    }
                }

                errores_futuros = errores_paso_anterior;
            }

            // Restauramos las activaciones más recientes de la ventana
            for u in 0..n {
                self.vertices[u]
                    .dato
                    .set_valor(historial[ultimo_t].1[u]);
            }

            ventanas_ejecutadas += 1;

            // Reporte detallado en la primera ventana y checkpoints periódicos cada 1 segundo
            if ventanas_ejecutadas == 1 {
                println!(
                    "\n--- Ventana inicial (t = {:.2}s | pasos: {} | MSE: {:.6}) ---",
                    inicio.elapsed().as_secs_f64(),
                    pasos_totales,
                    mse_actual
                );
                for u in 0..n {
                    let e_rec = ultimas_energias_recibidas[u];
                    let e_act = self.vertices[u].dato.valor_actual;
                    let diff_e = e_act - e_rec;
                    let diff_inh = self.vertices[u].dato.peso_inherente - inh_antes_ventana[u];
                    let diff_w: f64 = pesos_entrantes[u]
                        .iter()
                        .zip(pesos_antes_ventana[u].iter())
                        .map(|(nuevo, viejo)| nuevo - viejo)
                        .sum();

                    println!(
                        "  Neurona {} | Energía: {:.4} -> {:.4} ({} {:+.4}) | Peso inh: {:+.4} | Pesos aristas: {:+.4}",
                        self.vertices[u].dato.id,
                        e_rec,
                        e_act,
                        if diff_e >= 0.0 { "GANA" } else { "PIERDE" },
                        diff_e,
                        diff_inh,
                        diff_w
                    );
                }
            } else if ultimo_reporte.elapsed() >= Duration::from_secs(1) {
                println!(
                    "[t = {:.2}s] Pasos RNN: {} | Ventanas BPTT: {} | MSE: {:.6}",
                    inicio.elapsed().as_secs_f64(),
                    pasos_totales,
                    ventanas_ejecutadas,
                    mse_actual
                );
                ultimo_reporte = Instant::now();
            }
        }

        // 3. Guardamos todos los pesos topológicos aprendidos de vuelta en las aristas del grafo
        let mut balance_energia_final = 0.0;
        let mut balance_pesos_final = 0.0;

        println!(
            "\n--- Estado final tras {:.2}s ({} pasos RNN | {} ventanas BPTT) ---",
            inicio.elapsed().as_secs_f64(),
            pasos_totales,
            ventanas_ejecutadas
        );

        for u in 0..n {
            let id_u = self.vertices[u].dato.id.clone();
            let e_rec = ultimas_energias_recibidas[u];
            let e_act = self.vertices[u].dato.valor_actual;
            let diff_e = e_act - e_rec;
            balance_energia_final += diff_e;

            let inh_ini = pesos_inherentes_iniciales[u];
            let inh_fin = self.vertices[u].dato.peso_inherente;
            let diff_inh = inh_fin - inh_ini;

            println!(
                "Neurona {} | Energía: {:.4} -> {:.4} ({} {:+.4}) | Peso inherente: {:.4} -> {:.4} ({} {:+.4})",
                id_u,
                e_rec,
                e_act,
                if diff_e >= 0.0 { "GANA energía" } else { "PIERDE energía" },
                diff_e,
                inh_ini,
                inh_fin,
                if diff_inh >= 0.0 { "GANA peso" } else { "PIERDE peso" },
                diff_inh
            );

            for (k, &p_idx) in entrantes[u].iter().enumerate() {
                let id_pred = self.vertices[p_idx].dato.id.clone();
                let w_ini = pesos_iniciales[u][k];
                let w_fin = pesos_entrantes[u][k];
                let diff_w = w_fin - w_ini;
                balance_pesos_final += diff_w;

                let mut aux = self.vertices[p_idx].vecinos.p.clone();
                while let Some(nodo) = aux {
                    if nodo.borrow().d.destino.id == id_u {
                        nodo.borrow_mut().d.peso_topologico = w_fin;
                        break;
                    }
                    let sig = nodo.borrow().get_s();
                    aux = sig;
                }

                println!(
                    "   Arista cíclica {} -> {} | Peso topológico: {:.4} -> {:.4} ({} {:+.4})",
                    id_pred,
                    id_u,
                    w_ini,
                    w_fin,
                    if diff_w >= 0.0 { "GANA peso" } else { "PIERDE peso" },
                    diff_w
                );
            }
        }

        println!(
            "\n=== RESUMEN RNN: {:.2}s | {} pasos | MSE: {:.6} -> {:.6} | Balance energía: {:+.4} | Balance pesos: {:+.4} ===",
            inicio.elapsed().as_secs_f64(),
            pasos_totales,
            mse_inicial.unwrap_or(0.0),
            mse_actual,
            balance_energia_final,
            balance_pesos_final
        );

        pasos_totales
    }

    /// Versión silenciosa y optimizada de `propagacion_rnn` diseñada para benchmarks
    /// paralelos y análisis de pérdida de información en función del tiempo.
    pub fn propagacion_rnn_metricas(
        &mut self,
        id_origen: &str,
        energia_inicial: f64,
        objetivo_esperado: f64,
        tasa_aprendizaje: f64,
        funcion: FuncionActivacion,
        duracion_limite: Duration,
    ) -> MetricasRnn {
        let n = self.vertices.len();
        if n == 0 {
            return MetricasRnn {
                pasos_totales: 0,
                ventanas_bptt: 0,
                duracion_real: Duration::ZERO,
                mse_inicial: 0.0,
                mse_final: 0.0,
                energia_media_inicial: 0.0,
                energia_media_final: 0.0,
                perdida_energia_media: 0.0,
                curva_temporal: Vec::new(),
            };
        }

        let mut mapa_ids: HashMap<String, usize> = HashMap::with_capacity(n);
        for (i, vert) in self.vertices.iter().enumerate() {
            mapa_ids.insert(vert.dato.id.clone(), i);
        }

        let idx_origen = match mapa_ids.get(id_origen) {
            Some(&i) => i,
            None => 0,
        };

        // Construimos la lista de entradas recurrentes en O(n + |E|)
        let mut entrantes: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut pesos_entrantes: Vec<Vec<f64>> = vec![Vec::new(); n];

        for (p_idx, vert_p) in self.vertices.iter().enumerate() {
            let mut aux = vert_p.vecinos.p.clone();
            while let Some(nodo) = aux {
                let (dest_id, peso) = {
                    let b = nodo.borrow();
                    (b.d.destino.id.clone(), b.d.peso_topologico)
                };
                if let Some(&u_idx) = mapa_ids.get(&dest_id) {
                    entrantes[u_idx].push(p_idx);
                    pesos_entrantes[u_idx].push(peso);
                }
                let sig = nodo.borrow().get_s();
                aux = sig;
            }
        }

        self.vertices[idx_origen].dato.set_valor(energia_inicial);

        const VENTANA_BPTT: usize = 5;
        let inicio = Instant::now();
        let intervalo_muestreo = duracion_limite / 5;
        let mut proximo_muestreo = intervalo_muestreo;

        let mut pasos_totales: usize = 0;
        let mut ventanas_bptt: usize = 0;
        let mut mse_inicial: Option<f64> = None;
        let mut mse_actual: f64 = 0.0;
        let mut energia_media_inicial: Option<f64> = None;
        let mut energia_media_actual: f64 = 0.0;
        let mut ultimas_energias_recibidas = vec![0.0; n];
        let mut curva_temporal: Vec<PuntoTemporalPerdida> = Vec::with_capacity(8);

        let mut salidas_previas = vec![0.0; n];
        let mut nuevos_valores = vec![0.0; n];
        let mut energias_recibidas = vec![0.0; n];
        let mut historial: Vec<PasoHistorialMetricas> = Vec::with_capacity(VENTANA_BPTT);

        loop {
            if ventanas_bptt > 0 && inicio.elapsed() >= duracion_limite {
                break;
            }

            historial.clear();

            // 1. Propagación recurrente hacia adelante sin clonar Strings de Neurona
            for paso_w in 0..VENTANA_BPTT {
                if ventanas_bptt > 0 && paso_w > 0 && inicio.elapsed() >= duracion_limite {
                    break;
                }

                for u in 0..n {
                    salidas_previas[u] = self.vertices[u].dato.salida_ponderada();
                }

                let mut entradas_paso: Vec<Vec<f64>> = Vec::with_capacity(n);

                for u in 0..n {
                    if entrantes[u].is_empty() {
                        entradas_paso.push(Vec::new());
                        let val = self.vertices[u].dato.valor_actual;
                        energias_recibidas[u] = val;
                        nuevos_valores[u] = val;
                    } else {
                        let mut entradas_u = Vec::with_capacity(entrantes[u].len());
                        let mut producto_punto = 0.0;
                        for (&p, &w) in entrantes[u].iter().zip(pesos_entrantes[u].iter()) {
                            let s = salidas_previas[p];
                            entradas_u.push(s);
                            producto_punto += s * w;
                        }

                        let z = producto_punto + self.vertices[u].dato.sesgo;
                        let z_seguro = if z.is_finite() { z } else { 0.0 };
                        let val_nuevo = match funcion {
                            FuncionActivacion::Sigmoide => {
                                1.0 / (1.0 + (-z_seguro.clamp(-500.0, 500.0)).exp())
                            }
                            FuncionActivacion::Relu => z_seguro.max(0.0),
                            FuncionActivacion::Tanh => z_seguro.tanh(),
                            FuncionActivacion::Escalon => {
                                if z_seguro >= 0.0 {
                                    1.0
                                } else {
                                    0.0
                                }
                            }
                        };

                        entradas_paso.push(entradas_u);
                        energias_recibidas[u] = producto_punto;
                        nuevos_valores[u] = val_nuevo;
                    }
                }

                for u in 0..n {
                    self.vertices[u].dato.set_valor(nuevos_valores[u]);
                }

                ultimas_energias_recibidas.copy_from_slice(&energias_recibidas);
                historial.push((entradas_paso, nuevos_valores.clone()));
                pasos_totales += 1;
            }

            if historial.is_empty() {
                break;
            }

            let ultimo_t = historial.len() - 1;
            let valores_finales = &historial[ultimo_t].1;

            mse_actual = valores_finales
                .iter()
                .map(|&y| {
                    let e = objetivo_esperado - y;
                    0.5 * e * e
                })
                .sum::<f64>()
                / n as f64;
            energia_media_actual = valores_finales.iter().sum::<f64>() / n as f64;

            if mse_inicial.is_none() {
                mse_inicial = Some(mse_actual);
                energia_media_inicial = Some(energia_media_actual);
                curva_temporal.push(PuntoTemporalPerdida {
                    tiempo_ms: inicio.elapsed().as_secs_f64() * 1000.0,
                    pasos: pasos_totales,
                    mse: mse_actual,
                    energia_media: energia_media_actual,
                });
            }

            // 2. Retropropagación a través del tiempo (BPTT)
            let mut errores_futuros = vec![0.0; n];

            for t in (0..historial.len()).rev() {
                let (ref entradas_t, ref valores_t) = historial[t];
                let mut errores_paso_anterior = vec![0.0; n];

                for u in 0..n {
                    if entradas_t[u].is_empty() {
                        continue;
                    }

                    let error_objetivo = if t == ultimo_t {
                        objetivo_esperado - valores_t[u]
                    } else {
                        0.0
                    };
                    let error_u = (error_objetivo + errores_futuros[u]).clamp(-5.0, 5.0);

                    self.vertices[u].dato.set_valor(valores_t[u]);
                    let res = self.vertices[u].dato.backprop(
                        &entradas_t[u],
                        &mut pesos_entrantes[u],
                        error_u,
                        tasa_aprendizaje,
                        funcion,
                    );

                    let delta_inh =
                        (tasa_aprendizaje * res.delta * valores_t[u]).clamp(-0.05, 0.05);
                    self.vertices[u].dato.ajustar_peso_inherente(delta_inh);

                    for (k, &p_idx) in entrantes[u].iter().enumerate() {
                        errores_paso_anterior[p_idx] += res.errores_para_entradas[k];
                    }
                }

                errores_futuros = errores_paso_anterior;
            }

            for u in 0..n {
                self.vertices[u]
                    .dato
                    .set_valor(historial[ultimo_t].1[u]);
            }

            ventanas_bptt += 1;

            let transcurrido = inicio.elapsed();
            if !intervalo_muestreo.is_zero() && transcurrido >= proximo_muestreo {
                curva_temporal.push(PuntoTemporalPerdida {
                    tiempo_ms: transcurrido.as_secs_f64() * 1000.0,
                    pasos: pasos_totales,
                    mse: mse_actual,
                    energia_media: energia_media_actual,
                });
                while proximo_muestreo <= transcurrido {
                    proximo_muestreo += intervalo_muestreo;
                }
            }
        }

        let duracion_real = inicio.elapsed();

        // Guardamos los pesos aprendidos de vuelta en las aristas del grafo
        for u in 0..n {
            let id_u = self.vertices[u].dato.id.clone();
            for (k, &p_idx) in entrantes[u].iter().enumerate() {
                let w_fin = pesos_entrantes[u][k];
                let mut aux = self.vertices[p_idx].vecinos.p.clone();
                while let Some(nodo) = aux {
                    if nodo.borrow().d.destino.id == id_u {
                        nodo.borrow_mut().d.peso_topologico = w_fin;
                        break;
                    }
                    let sig = nodo.borrow().get_s();
                    aux = sig;
                }
            }
        }

        // Registramos punto final si no coincidió ya con el último muestreo
        if curva_temporal
            .last()
            .map(|p| p.pasos != pasos_totales)
            .unwrap_or(true)
        {
            curva_temporal.push(PuntoTemporalPerdida {
                tiempo_ms: duracion_real.as_secs_f64() * 1000.0,
                pasos: pasos_totales,
                mse: mse_actual,
                energia_media: energia_media_actual,
            });
        }

        let perdida_energia_media = (0..n)
            .map(|u| (ultimas_energias_recibidas[u] - self.vertices[u].dato.valor_actual).max(0.0))
            .sum::<f64>()
            / n as f64;

        MetricasRnn {
            pasos_totales,
            ventanas_bptt,
            duracion_real,
            mse_inicial: mse_inicial.unwrap_or(0.0),
            mse_final: mse_actual,
            energia_media_inicial: energia_media_inicial.unwrap_or(0.0),
            energia_media_final: energia_media_actual,
            perdida_energia_media,
            curva_temporal,
        }
    }
}

/// Iterador perezoso (streaming) que decodifica línea a línea un archivo `.g6`
/// devolviendo cada benchmark como un `Grafo<Neurona>`.
pub struct IteradorArchivoGraph6 {
    lineas: Lines<BufReader<File>>,
    numero_linea: usize,
    peso_inherente: f64,
    peso_topologico: f64,
}

impl Iterator for IteradorArchivoGraph6 {
    type Item = Result<Grafo<Neurona>, ErrorGraph6>;

    fn next(&mut self) -> Option<Self::Item> {
        for linea_res in self.lineas.by_ref() {
            self.numero_linea += 1;
            let linea_raw = match linea_res {
                Ok(l) => l,
                Err(e) => return Some(Err(ErrorGraph6::ErrorIo(e.to_string()))),
            };
            let linea = linea_raw.trim();
            if linea.is_empty() || linea == CABECERA_GRAPH6 {
                continue;
            }

            let res = Grafo::desde_graph6_con_pesos(
                linea,
                self.peso_inherente,
                self.peso_topologico,
            )
            .map_err(|detalle| ErrorGraph6::ErrorEnLinea {
                linea: self.numero_linea,
                detalle: Box::new(detalle),
            });
            return Some(res);
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn propagacion_neuronal_en_grafo_de_petersen() {
        let mut petersen: Grafo<Neurona> = Grafo::new();
        let neuronas: Vec<Neurona> = (0..10)
            .map(|i| Neurona::new(&format!("N{}", i), 1.0))
            .collect();

        for n in &neuronas {
            petersen.add_vertice(n.clone());
        }

        let aristas = [
            (0, 1), (1, 2), (2, 3), (3, 4), (4, 0), // Pentágono exterior
            (5, 7), (7, 9), (9, 6), (6, 8), (8, 5), // Estrella interior
            (0, 5), (1, 6), (2, 7), (3, 8), (4, 9), // Radios
        ];

        for (u, v) in aristas {
            petersen.add_arista_no_dirigida(neuronas[u].clone(), neuronas[v].clone(), 1.0);
        }

        petersen.propagacion_neuronal("N0", 1.0, 0.9, 0.5, FuncionActivacion::Sigmoide);

        // Todas las neuronas debieron recibir activación (> 0.0)
        for vert in &petersen.vertices {
            assert!(vert.dato.valor_actual > 0.0);
        }

        // Las aristas recorridas desde N0 debieron actualizar su peso topológico (distinto de 1.0)
        let n0 = petersen.obtener_vertice(Neurona::new("N0", 1.0)).unwrap();
        let arista_n1 = n0
            .obtener_vecino(Neurona::new("N1", 1.0))
            .expect("N0 debe conectar con N1");
        assert!((arista_n1.borrow().d.peso_topologico - 1.0).abs() > 1e-6);
    }

    #[test]
    fn propagacion_rnn_petersen_5_segundos() {
        let mut petersen: Grafo<Neurona> = Grafo::new();
        let neuronas: Vec<Neurona> = (0..10)
            .map(|i| Neurona::new(&format!("N{}", i), 1.0))
            .collect();

        for n in &neuronas {
            petersen.add_vertice(n.clone());
        }

        let aristas = [
            (0, 1), (1, 2), (2, 3), (3, 4), (4, 0), // Pentágono exterior
            (5, 7), (7, 9), (9, 6), (6, 8), (8, 5), // Estrella interior
            (0, 5), (1, 6), (2, 7), (3, 8), (4, 9), // Radios
        ];

        for (u, v) in aristas {
            petersen.add_arista_no_dirigida(neuronas[u].clone(), neuronas[v].clone(), 1.0);
        }

        let inicio = Instant::now();
        let pasos = petersen.propagacion_rnn(
            "N0",
            1.0,
            0.85,
            0.05,
            FuncionActivacion::Sigmoide,
            Duration::from_secs(5),
        );
        let transcurrido = inicio.elapsed();

        assert!(transcurrido >= Duration::from_secs(5));
        assert!(pasos > 0);

        for vert in &petersen.vertices {
            assert!(vert.dato.valor_actual.is_finite());
            assert!(vert.dato.peso_inherente.is_finite());
        }

        // Verificamos que la retroalimentación cíclica actualizó tanto N0 -> N1 como N1 -> N0
        let n0 = petersen.obtener_vertice(Neurona::new("N0", 1.0)).unwrap();
        let w_0_1 = n0
            .obtener_vecino(Neurona::new("N1", 1.0))
            .unwrap()
            .borrow()
            .d
            .peso_topologico;

        let n1 = petersen.obtener_vertice(Neurona::new("N1", 1.0)).unwrap();
        let w_1_0 = n1
            .obtener_vecino(Neurona::new("N0", 1.0))
            .unwrap()
            .borrow()
            .d
            .peso_topologico;

        assert!((w_0_1 - 1.0).abs() > 1e-6);
        assert!((w_1_0 - 1.0).abs() > 1e-6);
    }

    #[test]
    fn decodificar_petersen_graph6_en_grafo_de_neuronas() {
        let mut petersen = Grafo::desde_graph6("IheA@GUAo").expect("Petersen graph6 válido");

        assert_eq!(petersen.num_vertices, 10);
        assert_eq!(petersen.vertices.len(), 10);
        assert_eq!(petersen.num_aristas_no_dirigidas(), 15);

        // Verificamos que cada nodo sea una Neurona N0..N9 y tenga grado 3 (grafo 3-regular)
        for i in 0..10 {
            assert_eq!(petersen.vertices[i].dato.id, format!("N{}", i));
            assert_eq!(petersen.grado_vertice(i), Some(3));
        }

        // Comprobamos adyacencias clave (pentágono, radio, estrella) y no-adyacencias
        let n0 = petersen.obtener_vertice(Neurona::new("N0", 1.0)).unwrap();
        assert!(n0.buscar_vecino(Neurona::new("N1", 1.0)));
        assert!(n0.buscar_vecino(Neurona::new("N4", 1.0)));
        assert!(n0.buscar_vecino(Neurona::new("N5", 1.0)));
        assert!(!n0.buscar_vecino(Neurona::new("N2", 1.0)));

        // Verificamos integración completa ejecutando propagación neuronal sobre el grafo decodificado
        petersen.propagacion_neuronal("N0", 1.0, 0.9, 0.5, FuncionActivacion::Sigmoide);
        for vert in &petersen.vertices {
            assert!(vert.dato.valor_actual > 0.0);
        }
    }

    #[test]
    fn cargar_suite_benchmark_graph6_con_pesos_y_config() {
        let suite = "\
>>graph6<<
DqK
D~{

Gr`HOk
IheA@GUAo
";
        let grafos = Grafo::cargar_benchmark_graph6_con_pesos(suite, 0.75, 0.5)
            .expect("Suite graph6 válida");

        assert_eq!(grafos.len(), 4);

        // C5 (5 vértices, 5 aristas)
        assert_eq!(grafos[0].num_vertices, 5);
        assert_eq!(grafos[0].num_aristas_no_dirigidas(), 5);
        assert!((grafos[0].vertices[0].dato.peso_inherente - 0.75).abs() < 1e-9);

        // K5 (5 vértices, 10 aristas)
        assert_eq!(grafos[1].num_vertices, 5);
        assert_eq!(grafos[1].num_aristas_no_dirigidas(), 10);

        // Hipercubo Q3 (8 vértices, 12 aristas, 3-regular)
        assert_eq!(grafos[2].num_vertices, 8);
        assert_eq!(grafos[2].num_aristas_no_dirigidas(), 12);
        for i in 0..8 {
            assert_eq!(grafos[2].grado_vertice(i), Some(3));
        }

        // Petersen (10 vértices, 15 aristas)
        assert_eq!(grafos[3].num_vertices, 10);
        assert_eq!(grafos[3].num_aristas_no_dirigidas(), 15);

        // Configuración personalizada de neuronas
        let personalizado = Grafo::desde_graph6_con_config(
            "Bw",
            |i| Neurona::con_parametros(&format!("B{}", i), 0.1 * i as f64, -0.2, 1.5),
            0.25,
        )
        .unwrap();
        assert_eq!(personalizado.vertices[2].dato.id, "B2");
        assert!((personalizado.vertices[2].dato.sesgo - (-0.2)).abs() < 1e-9);
        assert!((personalizado.vertices[2].dato.peso_inherente - 1.5).abs() < 1e-9);
        let w = personalizado.vertices[0]
            .obtener_vecino(Neurona::new("B1", 1.0))
            .unwrap()
            .borrow()
            .d
            .peso_topologico;
        assert!((w - 0.25).abs() < 1e-9);
    }

    #[test]
    fn cargar_benchmark_desde_archivo_g6() {
        let ruta = std::env::temp_dir().join("arena_perceptron_benchmark_test.g6");
        std::fs::write(&ruta, ">>graph6<<DqK\nIheA@GUAo\n").expect("Escribir .g6 temporal");

        let resultado = Grafo::desde_archivo_graph6(&ruta);
        let _ = std::fs::remove_file(&ruta);

        let grafos = resultado.expect("Leer .g6 temporal");
        assert_eq!(grafos.len(), 2);
        assert_eq!(grafos[0].num_vertices, 5);
        assert_eq!(grafos[1].num_vertices, 10);
    }

    #[test]
    fn validar_base_de_datos_g6_completa() {
        let dir = Path::new("src/base_de_datos");
        if !dir.exists() {
            return;
        }

        let archivos =
            crate::Graph6::listar_archivos_graph6(dir).expect("Listar archivos .g6 de la base");
        assert!(!archivos.is_empty());

        let mut total_grafos = 0usize;
        for ruta in &archivos {
            let resumen = crate::Graph6::estadisticas_archivo_graph6(ruta)
                .unwrap_or_else(|e| panic!("Fallo validando {:?}: {}", ruta, e));
            assert!(resumen.total_grafos > 0);
            total_grafos += resumen.total_grafos;

            // Instanciamos el primer grafo de cada archivo como Grafo<Neurona> en modo streaming
            let mut iter = Grafo::iterar_archivo_graph6(ruta).expect("Abrir iterador .g6");
            let primero = iter
                .next()
                .expect("Archivo debe tener al menos un grafo")
                .expect("Primer grafo válido");
            assert!(primero.num_vertices > 0);
            assert_eq!(primero.vertices[0].dato.id, "N0");
        }

        assert!(total_grafos >= 20_000);
    }
}
