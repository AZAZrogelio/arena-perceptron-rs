# Arena Perceptron RS

An early-stage, experimental artificial neural network built completely from scratch in Rust. 

Unlike traditional feedforward networks that enforce strict layer-by-layer progression, this project investigates **non-layered graph topologies** and their effects on network memory, computational symmetry, and structural flexibility.

## 🧠 Key Features
* **Zero External Dependencies:** Built entirely with standard Rust without relying on external machine learning or linear algebra crates.
* **Arena-Allocated Graphs:** Implements node and edge memory management using `Vec` indices rather than traditional pointer-heavy graphs to maintain memory safety and cache locality.
* **Interior Mutability:** Leverages `Rc<RefCell<T>>` for flexible reference counting and mutation of non-layered neural structures across complex, cyclical topologies.
* **Topology Research:** Designed specifically to study non-standard architectures rather than raw predictive performance.

## 🚀 Current Status
**Early-Stage / Experimental**
This project is currently in the early phases of development. Core structures for arena allocation and perceptron nodes are being mapped out, and the non-layered routing logic is under active research.

## 🛠️ Tech Stack
* **Language:** Rust
* **Tools:** `rustup`, `rust-analyzer`

## 📦 Installation & Usage

Make sure you have Rust installed. Clone the repository and build the project using Cargo:

```bash
git clone [https://github.com/AZAZrogelio/arena-perceptron-rs.git](https://github.com/AZAZrogelio/arena-perceptron-rs.git)
cd arena-perceptron-rs
cargo build
