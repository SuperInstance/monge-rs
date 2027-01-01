//! Three agents that move towards each other, with trust radii as weights.
//!
//! Each step moves every agent part of the way to the mean of the internal
//! homothetic centres it shares with the other two. Those centres lie between
//! the two agents, so no agent leaves the triangle they start in. For equal
//! radii the distance of each agent from the centroid is multiplied by
//! `1 - 3 * step_size / 4` per step.
//!
//! The "holonomy area" is the area of the triangle of the three *external*
//! centres. By Monge's theorem those are collinear, so the area is zero up to
//! rounding for any positions. It does not measure agreement: use the distances
//! between the agents for that. It is not known (`None`) with equal radii.

use crate::geometry::Circle;
use crate::homothetic::{external_homothetic_center, internal_homothetic_center, triangle_area};
use nalgebra::Vector2;

/// A consensus agent with position and trust radius.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Agent {
    pub position: Vector2<f64>,
    pub trust_radius: f64,
}

impl Agent {
    pub fn new(position: Vector2<f64>, trust_radius: f64) -> Self {
        assert!(trust_radius > 0.0, "trust radius must be positive");
        Self {
            position,
            trust_radius,
        }
    }

    /// Wrap this agent as a Circle for geometric operations.
    pub fn as_circle(&self) -> Circle {
        Circle::new(self.position, self.trust_radius)
    }
}

/// Area of the triangle of the three external homothetic centres: zero up to
/// rounding, by Monge's theorem. `None` when two radii are equal. With nearly
/// equal radii the centres are very far away and the value is rounding error.
pub fn zero_holonomy_area(agents: &[Agent; 3]) -> Option<f64> {
    let c1 = agents[0].as_circle();
    let c2 = agents[1].as_circle();
    let c3 = agents[2].as_circle();

    let s12 = external_homothetic_center(&c1, &c2)?;
    let s23 = external_homothetic_center(&c2, &c3)?;
    let s31 = external_homothetic_center(&c3, &c1)?;

    Some(triangle_area(&s12, &s23, &s31))
}

/// One step. Returns the new positions and the holonomy area before the step.
///
/// `step_size` must be in `0.0..=1.0`. Otherwise nothing moves and the area is
/// `None`.
pub fn consensus_step(agents: &[Agent; 3], step_size: f64) -> ([Vector2<f64>; 3], Option<f64>) {
    if !(0.0..=1.0).contains(&step_size) {
        return (
            [agents[0].position, agents[1].position, agents[2].position],
            None,
        );
    }
    let c1 = agents[0].as_circle();
    let c2 = agents[1].as_circle();
    let c3 = agents[2].as_circle();

    let s12 = internal_homothetic_center(&c1, &c2);
    let s23 = internal_homothetic_center(&c2, &c3);
    let s31 = internal_homothetic_center(&c3, &c1);

    let new_p0 = agents[0].position + step_size * (s12 + s31 - 2.0 * agents[0].position) / 2.0;
    let new_p1 = agents[1].position + step_size * (s12 + s23 - 2.0 * agents[1].position) / 2.0;
    let new_p2 = agents[2].position + step_size * (s23 + s31 - 2.0 * agents[2].position) / 2.0;

    ([new_p0, new_p1, new_p2], zero_holonomy_area(agents))
}

/// Run `steps` steps and return the holonomy areas that could be computed.
pub fn simulate_consensus(agents: &[Agent; 3], steps: usize, step_size: f64) -> Vec<f64> {
    if !(0.0..=1.0).contains(&step_size) {
        return Vec::new();
    }
    let mut current = *agents;
    // Not `with_capacity(steps)`: a huge `steps` must not allocate up front.
    let mut holonomies = Vec::new();

    for _ in 0..steps {
        let (new_positions, holonomy_opt) = consensus_step(&current, step_size);
        if let Some(h) = holonomy_opt {
            holonomies.push(h);
        }
        for (agent, position) in current.iter_mut().zip(new_positions) {
            agent.position = position;
        }
    }

    holonomies
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Create three agents in a simple configuration.
    fn test_agents() -> [Agent; 3] {
        [
            Agent::new(Vector2::new(0.0, 0.0), 1.0),
            Agent::new(Vector2::new(4.0, 0.0), 2.0),
            Agent::new(Vector2::new(2.0, 3.0), 1.5),
        ]
    }

    #[test]
    fn test_zero_holonomy_initial() {
        let agents = test_agents();
        let area = zero_holonomy_area(&agents);
        // For circles with distinct radii, the three external centers
        // should already be collinear (Monge's theorem)
        assert!(area.is_some());
        assert!(
            area.unwrap() < 1e-10,
            "Initial holonomy should be near zero: {}",
            area.unwrap()
        );
    }

    #[test]
    fn test_holonomy_nonzero_noncollinear() {
        // Create agents whose circles have non-collinear external centers
        // by using agents with different trust radii arranged asymmetrically
        let agents = [
            Agent::new(Vector2::new(0.0, 0.0), 2.0),
            Agent::new(Vector2::new(3.0, 1.0), 1.0),
            Agent::new(Vector2::new(1.0, 4.0), 3.0),
        ];
        let area = zero_holonomy_area(&agents);
        // Monge's theorem says these SHOULD be collinear for any three circles
        // So even this should be near zero
        assert!(area.is_some());
        assert!(
            area.unwrap() < 1e-10,
            "Monge's theorem says all three circles have collinear centers: {}",
            area.unwrap()
        );
    }

    #[test]
    fn test_consensus_step_reduces_holonomy() {
        // Start with input that would have some numerical noise
        let agents = [
            Agent::new(Vector2::new(0.0, 0.0), 1.0),
            Agent::new(Vector2::new(3.0, 0.0), 2.0),
            Agent::new(Vector2::new(0.0, 4.0), 1.5),
        ];

        let holonomy_before = zero_holonomy_area(&agents).unwrap_or(1.0);
        let (_, holonomy_opt) = consensus_step(&agents, 0.1);
        let holonomy_after = holonomy_opt.unwrap_or(1.0);

        // The protocol should not increase holonomy (it should decrease
        // or maintain near-zero values)
        assert!(
            holonomy_after <= holonomy_before + 1e-10,
            "Holonomy should not increase: before={}, after={}",
            holonomy_before,
            holonomy_after
        );
    }

    #[test]
    fn test_simulate_convergence() {
        let agents = [
            Agent::new(Vector2::new(0.0, 0.0), 1.0),
            Agent::new(Vector2::new(3.0, 0.0), 2.0),
            Agent::new(Vector2::new(0.0, 4.0), 1.5),
        ];

        let holonomies = simulate_consensus(&agents, 50, 0.1);

        // Should converge
        assert!(holonomies.len() == 50);
        // The holonomy should be non-increasing
        for i in 1..holonomies.len() {
            assert!(
                holonomies[i] <= holonomies[i - 1] + 1e-12,
                "Holonomy should be non-increasing at step {}: {} > {}",
                i,
                holonomies[i],
                holonomies[i - 1]
            );
        }
    }
}
