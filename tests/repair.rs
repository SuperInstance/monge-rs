use monge_rs::consensus::{consensus_step, simulate_consensus, Agent};
use monge_rs::geometry::Circle;
use monge_rs::radical_axis::RadicalAxis;
use nalgebra::Vector2;

// A step is a move towards points between the agents, so no agent may leave
// their bounding box, whatever the radii. Seeded random cases.
#[test]
fn a_step_never_throws_agents_outside_their_bounding_box() {
    let mut seed = 11u64;
    let mut next = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (seed >> 40) as f64 / (1u64 << 24) as f64
    };
    for case in 0..500 {
        let agents: [Agent; 3] = std::array::from_fn(|i| {
            let r = match case % 3 {
                0 => 1.0 + 0.001 * i as f64,
                1 => 1.0,
                _ => 0.1 + next() * 5.0,
            };
            Agent::new(Vector2::new(next() * 10.0, next() * 10.0), r)
        });
        let (out, _) = consensus_step(&agents, 0.5);
        for axis in 0..2 {
            let lo = agents
                .iter()
                .map(|a| a.position[axis])
                .fold(f64::MAX, f64::min);
            let hi = agents
                .iter()
                .map(|a| a.position[axis])
                .fold(f64::MIN, f64::max);
            for p in &out {
                assert!(
                    p[axis] >= lo - 1e-9 && p[axis] <= hi + 1e-9,
                    "case {case}: {p}"
                );
            }
        }
    }
}

#[test]
fn a_bad_step_size_moves_nothing() {
    let a = [
        Agent::new(Vector2::new(0.0, 0.0), 1.0),
        Agent::new(Vector2::new(4.0, 0.0), 2.0),
        Agent::new(Vector2::new(2.0, 3.0), 1.5),
    ];
    let (out, holonomy) = consensus_step(&a, f64::NAN);
    assert_eq!(out, [a[0].position, a[1].position, a[2].position]);
    assert!(holonomy.is_none());
    assert!(simulate_consensus(&a, usize::MAX, -1.0).is_empty());
}

#[test]
fn cocycle_holds_for_large_coordinates() {
    let c = |x: f64, y: f64| Circle::new(Vector2::new(x, y), 1.0);
    assert!(RadicalAxis::check_cocycle(
        &c(1234567.1, 7654321.3),
        &c(-9876543.7, 1357911.9),
        &c(2468101.3, -1121314.7),
        &Vector2::new(3141592.6, 2718281.8),
    ));
}
