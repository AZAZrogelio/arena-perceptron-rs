pub struct Pila<T> {
    datos: Vec<T>,
}

impl<T> Pila<T> {
    pub fn new() -> Self {
        Pila { datos: Vec::new() }
    }

    // DFS apila al final
    pub fn add(&mut self, dato: T) {
        self.datos.push(dato);
    }

    // DFS desapila desde el final
    pub fn pop(&mut self) -> Option<T> {
        self.datos.pop()
    }

    pub fn es_vacia(&self) -> bool {
        self.datos.is_empty()
    }
}

impl<T> Default for Pila<T> {
    fn default() -> Self {
        Self::new()
    }
}
