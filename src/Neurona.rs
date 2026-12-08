use std::fmt;

/// Funciones de activación disponibles para una neurona.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FuncionActivacion {
    Sigmoide,
    Relu,
    Tanh,
    Escalon,
}

/// Resultado de un paso de retropropagación (backpropagation) en una neurona.
#[derive(Debug, Clone)]
pub struct ResultadoBackprop {
    /// Error recibido (`salida_esperada - valor_actual` en salida, o error entrante en capa oculta).
    pub error: f64,
    /// Gradiente local: `delta = error * f'(z)`.
    pub delta: f64,
    /// Error a retropropagar hacia cada neurona anterior (`delta * peso_i` antes de actualizar).
    pub errores_para_entradas: Vec<f64>,
}

#[derive(Debug, Clone)]
pub struct Neurona {
    pub id: String,
    pub valor_actual: f64,
    pub sesgo: f64,
    pub peso_inherente: f64,
}

// Dos neuronas representan el mismo nodo del grafo si comparten el mismo `id`,
// incluso si su `valor_actual` o `sesgo` cambian durante la propagación.
impl PartialEq for Neurona {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
    }
}

impl Eq for Neurona {}

impl fmt::Display for Neurona {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Neurona {} (valor: {:.4}, sesgo: {:.4}, peso_inherente: {:.4})",
            self.id, self.valor_actual, self.sesgo, self.peso_inherente
        )
    }
}

impl Neurona {
    pub fn new(id: &str, peso: f64) -> Self {
        Neurona {
            id: id.to_string(),
            valor_actual: 0.0,
            sesgo: 0.0,
            peso_inherente: peso,
        }
    }

    pub fn con_parametros(id: &str, valor_inicial: f64, sesgo: f64, peso_inherente: f64) -> Self {
        Neurona {
            id: id.to_string(),
            valor_actual: valor_inicial,
            sesgo,
            peso_inherente,
        }
    }

    // --- Getters y Setters ---

    pub fn get_id(&self) -> &str {
        &self.id
    }

    pub fn get_valor(&self) -> f64 {
        self.valor_actual
    }

    pub fn set_valor(&mut self, valor: f64) {
        self.valor_actual = valor;
    }

    pub fn get_sesgo(&self) -> f64 {
        self.sesgo
    }

    pub fn set_sesgo(&mut self, sesgo: f64) {
        self.sesgo = sesgo;
    }

    pub fn get_peso_inherente(&self) -> f64 {
        self.peso_inherente
    }

    pub fn set_peso_inherente(&mut self, peso: f64) {
        self.peso_inherente = peso;
    }

    // --- Cálculo vectorial y activación ---

    /// Calcula el producto punto entre entradas y pesos, suma el sesgo
    /// y aplica la función Sigmoide (actualiza y devuelve `valor_actual`).
    pub fn calcular_activacion(&mut self, vector_entradas: &[f64], vector_pesos: &[f64]) -> f64 {
        self.calcular_activacion_con(vector_entradas, vector_pesos, FuncionActivacion::Sigmoide)
    }

    /// Calcula el producto punto + sesgo aplicando la función de activación indicada.
    pub fn calcular_activacion_con(
        &mut self,
        vector_entradas: &[f64],
        vector_pesos: &[f64],
        funcion: FuncionActivacion,
    ) -> f64 {
        // 1. Verificamos que ambos vectores tengan el mismo tamaño (Regla de oro del producto punto)
        if vector_entradas.len() != vector_pesos.len() {
            println!("Error: Los vectores de entrada y pesos deben ser del mismo tamaño.");
            return self.valor_actual;
        }

        // 2. Multiplicación escalar (Producto Punto / Dot Product)
        let producto_punto: f64 = vector_entradas
            .iter()
            .zip(vector_pesos.iter())
            .map(|(entrada, peso)| entrada * peso)
            .sum();

        // 3. Sumamos el sesgo (Bias)
        let z = producto_punto + self.sesgo;

        // 4. Aplicamos la función de activación
        self.activar_valor(z, funcion)
    }

    /// Aplica directamente una función de activación a un potencial `z`.
    pub fn activar_valor(&mut self, z: f64, funcion: FuncionActivacion) -> f64 {
        let z_seguro = if z.is_finite() { z } else { 0.0 };
        self.valor_actual = match funcion {
            FuncionActivacion::Sigmoide => 1.0 / (1.0 + (-z_seguro.clamp(-500.0, 500.0)).exp()),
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
        self.valor_actual
    }

    /// Derivada de la función de activación evaluada en `self.valor_actual` (útil para ajuste/aprendizaje).
    pub fn derivada_activacion(&self, funcion: FuncionActivacion) -> f64 {
        match funcion {
            FuncionActivacion::Sigmoide => self.valor_actual * (1.0 - self.valor_actual),
            FuncionActivacion::Relu => {
                if self.valor_actual > 0.0 {
                    1.0
                } else {
                    0.0
                }
            }
            FuncionActivacion::Tanh => 1.0 - self.valor_actual * self.valor_actual,
            FuncionActivacion::Escalon => 0.0,
        }
    }

    // --- Señal, estado y ajuste ---

    /// Señal que emite esta neurona hacia sus vecinas ponderada por su peso inherente.
    pub fn salida_ponderada(&self) -> f64 {
        self.valor_actual * self.peso_inherente
    }

    /// Indica si la neurona supera o iguala un umbral de disparo.
    pub fn esta_activa(&self, umbral: f64) -> bool {
        self.valor_actual >= umbral
    }

    /// Ajusta el sesgo sumando un incremento `delta`.
    pub fn ajustar_sesgo(&mut self, delta: f64) {
        self.sesgo += delta;
    }

    /// Ajusta el peso inherente sumando un incremento `delta`.
    pub fn ajustar_peso_inherente(&mut self, delta: f64) {
        self.peso_inherente += delta;
    }

    /// Reinicia el valor de activación actual a 0.0.
    pub fn reiniciar(&mut self) {
        self.valor_actual = 0.0;
    }

    /// Imprime el estado actual de la neurona en consola.
    pub fn mostrar(&self) {
        println!("{}", self);
    }

    // --- Entrenamiento (Backpropagation) ---

    /// Ejecuta la fase hacia atrás (backpropagation) usando el `valor_actual` ya calculado:
    /// 1. Calcula `delta = error_entrante * derivada_activacion(funcion)`.
    /// 2. Calcula el error que debe retropropagarse a las entradas usando los pesos actuales.
    /// 3. Actualiza `vector_pesos` y `self.sesgo` con descenso de gradiente.
    pub fn backprop(
        &mut self,
        vector_entradas: &[f64],
        vector_pesos: &mut [f64],
        error_entrante: f64,
        tasa_aprendizaje: f64,
        funcion: FuncionActivacion,
    ) -> ResultadoBackprop {
        if vector_entradas.len() != vector_pesos.len() {
            println!("Error: Los vectores de entrada y pesos deben ser del mismo tamaño.");
            return ResultadoBackprop {
                error: error_entrante,
                delta: 0.0,
                errores_para_entradas: Vec::new(),
            };
        }

        // 1. Gradiente local de esta neurona
        let delta = error_entrante * self.derivada_activacion(funcion);

        // 2. Error a propagar hacia las neuronas anteriores (con los pesos ANTES de actualizar)
        let errores_para_entradas: Vec<f64> = vector_pesos.iter().map(|&w| delta * w).collect();

        // 3. Actualizamos los pesos de las aristas de entrada: w_i = w_i + lr * delta * x_i
        for (peso, &entrada) in vector_pesos.iter_mut().zip(vector_entradas.iter()) {
            *peso += tasa_aprendizaje * delta * entrada;
        }

        // 4. Actualizamos el sesgo (bias): b = b + lr * delta
        self.sesgo += tasa_aprendizaje * delta;

        ResultadoBackprop {
            error: error_entrante,
            delta,
            errores_para_entradas,
        }
    }

    /// Ejecuta un paso completo de entrenamiento supervisado para una muestra:
    /// propagación hacia adelante (`calcular_activacion_con`) + `backprop`.
    pub fn entrenar_paso(
        &mut self,
        vector_entradas: &[f64],
        vector_pesos: &mut [f64],
        salida_esperada: f64,
        tasa_aprendizaje: f64,
        funcion: FuncionActivacion,
    ) -> ResultadoBackprop {
        let salida = self.calcular_activacion_con(vector_entradas, vector_pesos, funcion);
        let error = salida_esperada - salida;
        self.backprop(
            vector_entradas,
            vector_pesos,
            error,
            tasa_aprendizaje,
            funcion,
        )
    }

    /// Entrena la neurona durante varias épocas sobre un conjunto de muestras `(entradas, esperado)`
    /// y devuelve el error cuadrático medio (MSE) de la última época.
    pub fn entrenar_epocas(
        &mut self,
        dataset: &[(&[f64], f64)],
        vector_pesos: &mut [f64],
        tasa_aprendizaje: f64,
        epocas: usize,
        funcion: FuncionActivacion,
    ) -> f64 {
        if dataset.is_empty() {
            return 0.0;
        }

        let mut mse = 0.0;
        for _ in 0..epocas {
            let mut suma_error_cuadrado = 0.0;
            for &(entradas, esperado) in dataset {
                let res = self.entrenar_paso(
                    entradas,
                    vector_pesos,
                    esperado,
                    tasa_aprendizaje,
                    funcion,
                );
                suma_error_cuadrado += 0.5 * res.error * res.error;
            }
            mse = suma_error_cuadrado / dataset.len() as f64;
        }
        mse
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Grafos::Grafo;

    #[test]
    fn crear_y_modificar_neurona() {
        let mut n = Neurona::new("N1", 1.5);
        assert_eq!(n.get_id(), "N1");
        assert_eq!(n.get_valor(), 0.0);
        assert_eq!(n.get_sesgo(), 0.0);
        assert_eq!(n.get_peso_inherente(), 1.5);

        n.set_sesgo(0.5);
        n.ajustar_sesgo(-0.25);
        assert!((n.get_sesgo() - 0.25).abs() < 1e-9);

        n.ajustar_peso_inherente(0.5);
        assert!((n.get_peso_inherente() - 2.0).abs() < 1e-9);
    }

    #[test]
    fn activacion_sigmoide_y_otras_funciones() {
        let mut n = Neurona::con_parametros("N2", 0.0, 0.0, 2.0);
        let entradas = vec![1.0, 0.5];
        let pesos = vec![0.5, -1.0];

        // producto punto = 0.5 - 0.5 = 0.0 -> sigmoide(0) = 0.5
        let val = n.calcular_activacion(&entradas, &pesos);
        assert!((val - 0.5).abs() < 1e-9);
        assert!((n.salida_ponderada() - 1.0).abs() < 1e-9);
        assert!(n.esta_activa(0.5));
        assert!((n.derivada_activacion(FuncionActivacion::Sigmoide) - 0.25).abs() < 1e-9);

        // ReLU con z negativo -> 0.0
        n.set_sesgo(-2.0);
        let val_relu = n.calcular_activacion_con(&entradas, &pesos, FuncionActivacion::Relu);
        assert_eq!(val_relu, 0.0);

        // Escalón con z positivo -> 1.0
        n.set_sesgo(1.0);
        let val_esc = n.calcular_activacion_con(&entradas, &pesos, FuncionActivacion::Escalon);
        assert_eq!(val_esc, 1.0);

        n.reiniciar();
        assert_eq!(n.get_valor(), 0.0);
    }

    #[test]
    fn igualdad_por_id_en_grafo() {
        let mut n1 = Neurona::new("N0", 1.0);
        let n2 = Neurona::new("N1", 1.0);

        let mut g = Grafo::new();
        g.add_vertice(n1.clone());
        g.add_vertice(n2.clone());
        g.add_arista_no_dirigida(n1.clone(), n2.clone(), 0.8);

        // Aunque cambie valor_actual, sigue identificándose como la misma neurona N0
        n1.set_valor(0.95);
        assert!(g.obtener_vertice(n1).is_some());
    }

    #[test]
    fn backprop_actualiza_pesos_sesgo_y_propaga_error() {
        let mut n = Neurona::con_parametros("N_out", 0.0, 0.0, 1.0);
        let entradas = [1.0, 2.0];
        let mut pesos = [0.5, -0.25];
        let pesos_iniciales = pesos;

        // Forward: z = 1.0*0.5 + 2.0*(-0.25) + 0.0 = 0.0 -> y = 0.5
        // Error esperado: 1.0 - 0.5 = 0.5
        // Derivada sigmoide en 0.5: 0.25 -> delta = 0.125
        let res = n.entrenar_paso(&entradas, &mut pesos, 1.0, 0.4, FuncionActivacion::Sigmoide);

        assert!((res.error - 0.5).abs() < 1e-9);
        assert!((res.delta - 0.125).abs() < 1e-9);
        // Errores propagados deben usar los pesos ANTES de actualizar
        assert!((res.errores_para_entradas[0] - 0.125 * pesos_iniciales[0]).abs() < 1e-9);
        assert!((res.errores_para_entradas[1] - 0.125 * pesos_iniciales[1]).abs() < 1e-9);
        // Pesos y sesgo actualizados: w_i += 0.4 * 0.125 * x_i
        assert!((pesos[0] - (0.5 + 0.05)).abs() < 1e-9);
        assert!((pesos[1] - (-0.25 + 0.10)).abs() < 1e-9);
        assert!((n.get_sesgo() - 0.05).abs() < 1e-9);
    }

    #[test]
    fn entrenar_compuerta_and_con_backprop() {
        let mut n = Neurona::new("N_AND", 1.0);
        let mut pesos = [0.2, -0.3];
        let dataset: [(&[f64], f64); 4] = [
            (&[0.0, 0.0], 0.0),
            (&[0.0, 1.0], 0.0),
            (&[1.0, 0.0], 0.0),
            (&[1.0, 1.0], 1.0),
        ];

        let mse_final = n.entrenar_epocas(
            &dataset,
            &mut pesos,
            0.5,
            2000,
            FuncionActivacion::Sigmoide,
        );

        assert!(mse_final < 0.01);
        assert!(n.calcular_activacion(&[0.0, 0.0], &pesos) < 0.15);
        assert!(n.calcular_activacion(&[0.0, 1.0], &pesos) < 0.15);
        assert!(n.calcular_activacion(&[1.0, 0.0], &pesos) < 0.15);
        assert!(n.calcular_activacion(&[1.0, 1.0], &pesos) > 0.85);
    }
}
