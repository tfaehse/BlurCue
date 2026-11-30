//! Deterministic linear assignment for ByteTrack association.
//!
//! Shortest-augmenting-path implementation of the Hungarian algorithm on a
//! rectangular cost matrix. Forbidden pairs are given infinite cost. Ties are
//! broken deterministically: the first row/column order wins, so identical
//! inputs always produce identical assignments.

/// Assignment cost. The engine configures IoU distance (1 - IoU) with gates.
#[derive(Clone, Debug, PartialEq)]
pub struct CostMatrix {
    rows: usize,
    cols: usize,
    costs: Vec<f64>, // row-major; f64::INFINITY = forbidden
}

impl CostMatrix {
    pub fn new(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            costs: vec![f64::INFINITY; rows * cols],
        }
    }

    pub fn set(&mut self, row: usize, col: usize, cost: f64) {
        self.costs[row * self.cols + col] = cost;
    }

    pub fn get(&self, row: usize, col: usize) -> f64 {
        self.costs[row * self.cols + col]
    }

    /// Solve; returns pairs (row, col) with finite total cost. Rows and cols
    /// without a partner are unmatched.
    // The shortest-augmenting-path kernel indexes several parallel arrays
    // (potentials, matches, ways, minima) by column simultaneously; index
    // loops are the clearest faithful port.
    #[allow(clippy::needless_range_loop)]
    pub fn solve(&self) -> Vec<(usize, usize)> {
        let n = self.rows.max(self.cols);
        if n == 0 {
            return Vec::new();
        }
        // Forbidden pairs are padded to a square matrix. The pad cost is
        // strictly above every real cost, so the minimum-cost perfect
        // matching first minimizes the number of pad pairs, then the real
        // cost — exactly "assign as many legal pairs as possible, cheapest
        // first". Potentials stay bounded (n * pad), keeping the solver
        // numerically well-behaved.
        let mut max_real = 0.0f64;
        for r in 0..self.rows {
            for c in 0..self.cols {
                let v = self.get(r, c);
                if v.is_finite() {
                    max_real = max_real.max(v);
                }
            }
        }
        let pad = if max_real > 0.0 { max_real + 1.0 } else { 2.0 };
        let mut cost = vec![pad; n * n];
        for r in 0..self.rows {
            for c in 0..self.cols {
                let v = self.get(r, c);
                if v.is_finite() {
                    cost[r * n + c] = v;
                }
            }
        }

        // Potentials and match bookkeeping.
        const INF: f64 = f64::INFINITY;
        let mut u = vec![0.0f64; n + 1];
        let mut v = vec![0.0f64; n + 1];
        let mut p = vec![usize::MAX; n + 1]; // p[j] = row matched to col j
        let mut way = vec![usize::MAX; n + 1];

        for i in 0..n {
            p[n] = i;
            let mut j0 = n;
            let mut minv = vec![INF; n + 1];
            let mut used = vec![false; n + 1];
            loop {
                used[j0] = true;
                let i0 = p[j0];
                let mut delta = INF;
                let mut j1 = usize::MAX;
                for j in 0..n {
                    if !used[j] {
                        let cur = cost[i0 * n + j] - u[i0 + 1] - v[j];
                        if cur < minv[j] {
                            minv[j] = cur;
                            way[j] = j0;
                        }
                        if minv[j] < delta {
                            delta = minv[j];
                            j1 = j;
                        }
                    }
                }
                if j1 == usize::MAX {
                    // No finite option anywhere: nothing more can be assigned.
                    break;
                }
                for j in 0..=n {
                    if used[j] {
                        u[p[j] + 1] += delta;
                        v[j] -= delta;
                    } else {
                        minv[j] -= delta;
                    }
                }
                j0 = j1;
                if p[j0] == usize::MAX {
                    break;
                }
            }
            // Augment along the found path; the chain terminates at the
            // virtual column `n` whose way-pointer anchors the path.
            if j0 != n {
                while j0 != n {
                    let j1 = way[j0];
                    p[j0] = p[j1];
                    j0 = j1;
                }
            }
        }

        let mut out = Vec::new();
        for j in 0..n {
            if p[j] != usize::MAX
                && p[j] < self.rows
                && j < self.cols
                && self.get(p[j], j).is_finite()
            {
                out.push((p[j], j));
            }
        }
        out.sort_unstable();
        out
    }

    /// True when the matrix has no finite cost at all (nothing assignable).
    pub fn is_empty(&self) -> bool {
        self.costs.iter().all(|c| !c.is_finite())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_assignment() {
        let mut m = CostMatrix::new(3, 3);
        for i in 0..3 {
            for j in 0..3 {
                m.set(i, j, if i == j { 0.1 } else { 10.0 });
            }
        }
        assert_eq!(m.solve(), vec![(0, 0), (1, 1), (2, 2)]);
    }

    #[test]
    fn forbidden_costs_are_never_assigned() {
        let mut m = CostMatrix::new(2, 2);
        m.set(0, 0, 0.1);
        m.set(0, 1, f64::INFINITY);
        m.set(1, 0, f64::INFINITY);
        m.set(1, 1, 0.2);
        assert_eq!(m.solve(), vec![(0, 0), (1, 1)]);
    }

    #[test]
    fn more_tracks_than_detections() {
        let mut m = CostMatrix::new(3, 1);
        m.set(0, 0, 0.9);
        m.set(1, 0, 0.2);
        m.set(2, 0, 0.5);
        assert_eq!(m.solve(), vec![(1, 0)]);
    }

    #[test]
    fn deterministic_tie_break() {
        // Two identical costs: first row order wins, twice in a row.
        let build = || {
            let mut m = CostMatrix::new(2, 2);
            m.set(0, 0, 0.5);
            m.set(0, 1, 0.5);
            m.set(1, 0, 0.5);
            m.set(1, 1, 0.5);
            m
        };
        assert_eq!(build().solve(), build().solve());
    }

    #[test]
    fn optimal_assignment_on_swap_case() {
        // Classic crossing: greedy would mismatch, optimal assignment wins.
        let mut m = CostMatrix::new(2, 2);
        m.set(0, 0, 0.9);
        m.set(0, 1, 0.1);
        m.set(1, 0, 0.1);
        m.set(1, 1, 0.9);
        let sol = m.solve();
        assert_eq!(sol, vec![(0, 1), (1, 0)]);
    }
}
