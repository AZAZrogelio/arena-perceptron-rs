use std::cell::RefCell;
use std::rc::{Rc, Weak};

pub type Enlace<T> = Option<Rc<RefCell<NodoD<T>>>>;
pub type EnlaceDebil<T> = Option<Weak<RefCell<NodoD<T>>>>;

pub struct NodoD<T> {
    pub d: T,
    pub s: Enlace<T>,
    pub a: EnlaceDebil<T>,
}

impl<T> NodoD<T> {
    pub fn nuevo(d: T) -> Self {
        Self {
            d,
            s: None,
            a: None,
        }
    }

    pub fn get_s(&self) -> Enlace<T> {
        self.s.clone()
    }

    pub fn get_a(&self) -> Enlace<T> {
        self.a.as_ref().and_then(Weak::upgrade)
    }

    pub fn get_d(&self) -> &T {
        &self.d
    }

    pub fn set_s(&mut self, s: Enlace<T>) {
        self.s = s;
    }

    pub fn set_a(&mut self, a: Enlace<T>) {
        self.a = a.as_ref().map(Rc::downgrade);
    }

    pub fn set_d(&mut self, d: T) {
        self.d = d;
    }
}
