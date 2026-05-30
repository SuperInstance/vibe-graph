use crate::VibeGraph;
use serde::{Deserialize, Serialize};

/// A named subgraph — a "venue" with its own JEPA-style reader.
///
/// Wraps a reference set of node indices into a `VibeGraph` and tracks
/// a history of venue-vibe observations over time.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Venue {
    /// Human-readable name.
    pub name: String,
    /// Indices into the parent `VibeGraph`.
    pub node_ids: Vec<usize>,
    /// Per-node weight for the weighted average (defaults to uniform).
    pub weights: Vec<f64>,
    /// Rolling history of `venue_vibe` snapshots.
    pub personality_vector: Vec<f64>,
}

impl Venue {
    /// Create a new venue with uniform weights.
    pub fn new(name: impl Into<String>, node_ids: Vec<usize>) -> Self {
        let n = node_ids.len();
        let w = if n > 0 {
            vec![1.0 / n as f64; n]
        } else {
            vec![]
        };
        Self {
            name: name.into(),
            node_ids,
            weights: w,
            personality_vector: Vec::new(),
        }
    }

    /// Create a venue with custom weights (must match `node_ids` length).
    pub fn with_weights(name: impl Into<String>, node_ids: Vec<usize>, weights: Vec<f64>) -> Self {
        assert_eq!(
            node_ids.len(),
            weights.len(),
            "node_ids and weights must have the same length"
        );
        Self {
            name: name.into(),
            node_ids,
            weights,
            personality_vector: Vec::new(),
        }
    }

    /// Weighted average vibe of the contained nodes.
    pub fn venue_vibe(&self, graph: &VibeGraph) -> f64 {
        if self.node_ids.is_empty() {
            return 0.0;
        }
        self.node_ids
            .iter()
            .zip(&self.weights)
            .map(|(&id, w)| graph.extract(id) * w)
            .sum()
    }

    /// Record the current venue vibe into the personality vector and return it.
    pub fn snapshot(&mut self, graph: &VibeGraph) -> f64 {
        let v = self.venue_vibe(graph);
        self.personality_vector.push(v);
        v
    }

    /// Return a copy of the personality vector (history of venue vibes over time).
    pub fn personality_vector(&self) -> Vec<f64> {
        self.personality_vector.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ring, star};
    use serde_json;

    const TOL: f64 = 1e-10;

    // 1. Empty venue returns zero vibe
    #[test]
    fn empty_venue() {
        let g = ring(3, 0.1);
        let v = Venue::new("void", vec![]);
        assert!((v.venue_vibe(&g) - 0.0).abs() < TOL);
    }

    // 2. Single-node venue reads correctly
    #[test]
    fn single_node_venue() {
        let mut g = ring(3, 0.1);
        g.inject(1, 42.0);
        let v = Venue::new("spot", vec![1]);
        assert!((v.venue_vibe(&g) - 42.0).abs() < TOL);
    }

    // 3. Multi-node weighted average
    #[test]
    fn weighted_average() {
        let mut g = ring(4, 0.1);
        g.inject(0, 10.0);
        g.inject(1, 20.0);
        // uniform weights: [0.5, 0.5]
        let v = Venue::new("pair", vec![0, 1]);
        assert!((v.venue_vibe(&g) - 15.0).abs() < TOL);
    }

    // 4. Custom weights
    #[test]
    fn custom_weights() {
        let mut g = ring(3, 0.1);
        g.inject(0, 0.0);
        g.inject(1, 100.0);
        // weight all on node 1
        let v = Venue::with_weights("biased", vec![0, 1], vec![0.0, 1.0]);
        assert!((v.venue_vibe(&g) - 100.0).abs() < TOL);
    }

    // 5. Snapshot appends to personality vector
    #[test]
    fn snapshot_builds_personality() {
        let mut g = star(4, 0.2);
        g.inject(0, 10.0);
        let mut v = Venue::new("hub", vec![0]);
        let s1 = v.snapshot(&g);
        g.inject(0, 5.0);
        let s2 = v.snapshot(&g);
        assert_eq!(v.personality_vector(), vec![s1, s2]);
        assert!((s1 - 10.0).abs() < TOL);
        assert!((s2 - 15.0).abs() < TOL);
    }

    // 6. Personality vector tracks over diffuse steps
    #[test]
    fn personality_tracks_diffusion() {
        let mut g = ring(5, 0.2);
        g.inject(0, 50.0);
        let mut v = Venue::new("ring-venue", vec![0, 1, 2]);
        for _ in 0..10 {
            v.snapshot(&g);
            g.diffuse(1);
        }
        assert_eq!(v.personality_vector().len(), 10);
    }

    // 7. Serde roundtrip
    #[test]
    fn venue_serde_roundtrip() {
        let mut v = Venue::new("test", vec![0, 1]);
        v.personality_vector.push(1.0);
        v.personality_vector.push(2.0);
        let json = serde_json::to_string(&v).unwrap();
        let v2: Venue = serde_json::from_str(&json).unwrap();
        assert_eq!(v2.name, "test");
        assert_eq!(v2.node_ids, vec![0, 1]);
        assert_eq!(v2.personality_vector, vec![1.0, 2.0]);
    }

    // 8. Mismatched weights panics
    #[test]
    #[should_panic]
    fn mismatched_weights_panics() {
        Venue::with_weights("bad", vec![0, 1], vec![1.0]);
    }
}
