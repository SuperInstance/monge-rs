# Changelog

## 0.2.0

- `consensus_step` moves agents towards the internal homothetic centres. Before, nearly equal radii flung them far away.
- A `step_size` outside 0..=1 moves nothing. `simulate_consensus` no longer allocates from `steps`.
- `check_cocycle` judges the difference relative to the size of the terms.
- The holonomy area is documented as what it is: zero by Monge's theorem, not a measure of agreement.
- Licence is MIT.
