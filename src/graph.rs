use serde::{Deserialize, Serialize};

/// Directed graph where each node carries a `vibe` scalar and edges carry `coupling` weights.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VibeGraph {
    /// Per-node vibe scalar.
    pub vibes: Vec<f64>,
    /// Adjacency list: `edges[i]` contains `(target, coupling)` pairs for node `i`.
    pub edges: Vec<Vec<(usize, f64)>>,
}

impl VibeGraph {
    /// Create an empty graph with `n` nodes (all vibes zero, no edges).
    pub fn new(n: usize) -> Self {
        Self {
            vibes: vec![0.0; n],
            edges: vec![Vec::new(); n],
        }
    }

    /// Number of nodes.
    pub fn len(&self) -> usize {
        self.vibes.len()
    }

    /// True when the graph has zero nodes.
    pub fn is_empty(&self) -> bool {
        self.vibes.is_empty()
    }

    /// Add a directed edge `from → to` with the given coupling weight.
    pub fn add_edge(&mut self, from: usize, to: usize, coupling: f64) {
        assert!(from < self.len() && to < self.len(), "edge indices out of range");
        self.edges[from].push((to, coupling));
    }

    /// Spread vibes along edges weighted by coupling, for `steps` iterations.
    ///
    /// Each step: every node sends `vibe * coupling` to each neighbour.
    /// The amount sent is subtracted from the source and added to the target,
    /// conserving total vibe.
    pub fn diffuse(&mut self, steps: usize) {
        for _ in 0..steps {
            let mut deltas = vec![0.0; self.len()];
            for src in 0..self.len() {
                for &(dst, coupling) in &self.edges[src] {
                    let amount = self.vibes[src] * coupling;
                    deltas[src] -= amount;
                    deltas[dst] += amount;
                }
            }
            for (vibe, delta) in self.vibes.iter_mut().zip(&deltas) {
                *vibe += delta;
            }
        }
    }

    /// Add vibe `amount` to node `node_id`.
    pub fn inject(&mut self, node_id: usize, amount: f64) {
        assert!(node_id < self.len(), "node_id out of range");
        self.vibes[node_id] += amount;
    }

    /// Read node `node_id`'s current vibe.
    pub fn extract(&self, node_id: usize) -> f64 {
        assert!(node_id < self.len(), "node_id out of range");
        self.vibes[node_id]
    }

    /// Sum of all node vibes.
    pub fn total_vibe(&self) -> f64 {
        self.vibes.iter().sum()
    }

    /// L2 distance from uniform distribution — measures how far the graph is
    /// from having equal vibes everywhere.
    pub fn equilibrium_distance(&self) -> f64 {
        if self.is_empty() {
            return 0.0;
        }
        let uniform = self.total_vibe() / self.len() as f64;
        self.vibes
            .iter()
            .map(|v| (v - uniform).powi(2))
            .sum::<f64>()
            .sqrt()
    }
}

// ── Construction helpers ────────────────────────────────────────────

/// Build a graph from an adjacency list of `(from, to, coupling)` triples.
pub fn from_adjacency(n: usize, triples: &[(usize, usize, f64)]) -> VibeGraph {
    let mut g = VibeGraph::new(n);
    for &(from, to, coupling) in triples {
        g.add_edge(from, to, coupling);
    }
    g
}

/// Star topology: node 0 connects bidirectionally to every other node.
///
/// `coupling` is the edge weight on both directions.
pub fn star(n: usize, coupling: f64) -> VibeGraph {
    let mut g = VibeGraph::new(n);
    for i in 1..n {
        g.add_edge(0, i, coupling);
        g.add_edge(i, 0, coupling);
    }
    g
}

/// Ring topology: each node `i` has a directed edge to `(i+1) % n`.
pub fn ring(n: usize, coupling: f64) -> VibeGraph {
    let mut g = VibeGraph::new(n);
    for i in 0..n {
        g.add_edge(i, (i + 1) % n, coupling);
    }
    g
}

/// Mesh (complete graph): every node has directed edges to every other node.
pub fn mesh(n: usize, coupling: f64) -> VibeGraph {
    let mut g = VibeGraph::new(n);
    for i in 0..n {
        for j in 0..n {
            if i != j {
                g.add_edge(i, j, coupling);
            }
        }
    }
    g
}

// ── Tests ───────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json;

    const TOL: f64 = 1e-10;

    // 1. Empty graph
    #[test]
    fn empty_graph() {
        let g = VibeGraph::new(0);
        assert!(g.is_empty());
        assert_eq!(g.len(), 0);
        assert_eq!(g.total_vibe(), 0.0);
    }

    // 2. Single node inject/extract
    #[test]
    fn inject_extract() {
        let mut g = VibeGraph::new(1);
        g.inject(0, 42.0);
        assert!((g.extract(0) - 42.0).abs() < TOL);
    }

    // 3. Total vibe after multiple injects
    #[test]
    fn total_vibe_multiple_injects() {
        let mut g = VibeGraph::new(3);
        g.inject(0, 10.0);
        g.inject(1, 20.0);
        g.inject(2, 30.0);
        assert!((g.total_vibe() - 60.0).abs() < TOL);
    }

    // 4. Equilibrium distance is zero for uniform vibes
    #[test]
    fn equilibrium_zero_when_uniform() {
        let mut g = VibeGraph::new(4);
        for i in 0..4 {
            g.inject(i, 5.0);
        }
        assert!(g.equilibrium_distance() < TOL);
    }

    // 5. Equilibrium distance positive for non-uniform
    #[test]
    fn equilibrium_positive_when_skewed() {
        let mut g = VibeGraph::new(4);
        g.inject(0, 100.0);
        assert!(g.equilibrium_distance() > 0.0);
    }

    // 6. Conservation through diffuse — ring
    #[test]
    fn diffuse_conserves_ring() {
        let mut g = ring(5, 0.1);
        g.inject(0, 100.0);
        let before = g.total_vibe();
        g.diffuse(100);
        assert!((g.total_vibe() - before).abs() < TOL);
    }

    // 7. Conservation through diffuse — star
    #[test]
    fn diffuse_conserves_star() {
        let mut g = star(6, 0.2);
        g.inject(0, 50.0);
        let before = g.total_vibe();
        g.diffuse(50);
        assert!((g.total_vibe() - before).abs() < TOL);
    }

    // 8. Conservation through diffuse — mesh
    #[test]
    fn diffuse_conserves_mesh() {
        let mut g = mesh(4, 0.05);
        g.inject(1, 33.0);
        let before = g.total_vibe();
        g.diffuse(200);
        assert!((g.total_vibe() - before).abs() < TOL);
    }

    // 9. Diffusion actually moves vibes toward equilibrium
    #[test]
    fn diffuse_reduces_equilibrium() {
        let mut g = ring(10, 0.15);
        g.inject(0, 100.0);
        let d0 = g.equilibrium_distance();
        g.diffuse(50);
        let d1 = g.equilibrium_distance();
        assert!(d1 < d0);
    }

    // 10. from_adjacency helper
    #[test]
    fn from_adjacency_builds() {
        let g = from_adjacency(3, &[(0, 1, 0.5), (1, 2, 0.3)]);
        assert_eq!(g.len(), 3);
        assert_eq!(g.edges[0].len(), 1);
        assert_eq!(g.edges[1].len(), 1);
        assert_eq!(g.edges[2].len(), 0);
    }

    // 11. star connectivity
    #[test]
    fn star_connectivity() {
        let g = star(5, 0.1);
        // node 0 has 4 outgoing, 4 incoming total (bidirectional)
        assert_eq!(g.edges[0].len(), 4); // 0 -> [1,2,3,4]
        assert_eq!(g.edges[1].len(), 1); // 1 -> 0
    }

    // 12. ring connectivity
    #[test]
    fn ring_connectivity() {
        let g = ring(4, 0.1);
        for i in 0..4 {
            assert_eq!(g.edges[i].len(), 1);
            assert_eq!(g.edges[i][0].0, (i + 1) % 4);
        }
    }

    // 13. mesh connectivity
    #[test]
    fn mesh_connectivity() {
        let g = mesh(3, 0.1);
        // each node has edges to 2 others
        for i in 0..3 {
            assert_eq!(g.edges[i].len(), 2);
        }
    }

    // 14. Zero steps diffuse is no-op
    #[test]
    fn diffuse_zero_steps() {
        let mut g = ring(3, 0.5);
        g.inject(0, 10.0);
        let before = g.vibes.clone();
        g.diffuse(0);
        assert_eq!(g.vibes, before);
    }

    // 15. Serde roundtrip
    #[test]
    fn serde_roundtrip() {
        let mut g = mesh(3, 0.1);
        g.inject(0, 42.0);
        let json = serde_json::to_string(&g).unwrap();
        let g2: VibeGraph = serde_json::from_str(&json).unwrap();
        assert_eq!(g2.vibes, g.vibes);
        assert_eq!(g2.edges, g.edges);
    }

    // 16. Clone produces identical graph
    #[test]
    fn clone_identical() {
        let mut g = star(4, 0.2);
        g.inject(0, 7.0);
        let c = g.clone();
        assert_eq!(c.vibes, g.vibes);
        assert_eq!(c.edges, g.edges);
    }

    // 17. Negative injection
    #[test]
    fn negative_inject() {
        let mut g = VibeGraph::new(2);
        g.inject(0, 10.0);
        g.inject(0, -3.0);
        assert!((g.extract(0) - 7.0).abs() < TOL);
    }

    // 18. Diffuse with zero coupling is no-op
    #[test]
    fn diffuse_zero_coupling() {
        let mut g = ring(3, 0.0);
        g.inject(0, 100.0);
        let before = g.vibes.clone();
        g.diffuse(10);
        assert_eq!(g.vibes, before);
    }

    // 19. Single node graph equilibrium
    #[test]
    fn single_node_equilibrium() {
        let mut g = VibeGraph::new(1);
        g.inject(0, 5.0);
        assert!(g.equilibrium_distance() < TOL);
    }

    // 20. Large graph diffuse conservation
    #[test]
    fn large_graph_conservation() {
        let mut g = mesh(20, 0.01);
        g.inject(10, 1000.0);
        g.inject(5, -500.0);
        let before = g.total_vibe();
        g.diffuse(500);
        assert!((g.total_vibe() - before).abs() < 1e-6);
    }

    // 21. Panics on out-of-range node_id
    #[test]
    #[should_panic]
    fn inject_out_of_range() {
        let mut g = VibeGraph::new(2);
        g.inject(5, 1.0);
    }

    // 22. Panics on out-of-range edge
    #[test]
    #[should_panic]
    fn edge_out_of_range() {
        let mut g = VibeGraph::new(2);
        g.add_edge(0, 5, 0.1);
    }
}
