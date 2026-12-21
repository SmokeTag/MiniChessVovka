//! Monte Carlo tree search with a policy-value network at the leaves.
//!
//! Phase 3 of Minihouse Zero. The tree lives here and the network lives in Python: Rust
//! descends until it has a batch of leaves that need evaluating, hands their encoded
//! planes across one call, and takes back priors and values. That inversion is the whole
//! design (see docs/ZERO.md) -- Rust threads calling *into* torch would serialise on the
//! GIL and give up the parallelism they were spawned for.
//!
//! The batch comes from **virtual loss**: a descent that reaches an unevaluated leaf
//! marks the path as if it had lost, so the next descent in the same `collect` goes
//! somewhere else. Without it every descent in a batch returns the same leaf and the
//! batch is worth one simulation.
//!
//! Nodes and edges are flat `Vec`s addressed by index. No `Rc`, no `RefCell`, and no
//! `GameState` per node: a descent walks a single scratch board with `make_ai_move` and
//! rewinds it with `undo_ai_move`, which is why a simulation costs two cheap move
//! applications per ply rather than a board clone.
//!
//! **Values are always in the frame of the side to move at that node**, matching the
//! network's own convention, so `backup` flips sign at every step up the path.
//!
//! **A tree outlives the move it chose.** `advance_to` re-roots onto the position that
//! was actually reached -- the subtree under the move played is already the right tree
//! for it -- so the next search starts with those visits banked instead of an empty
//! root. It matches by position rather than by move so a caller does not have to tell
//! the tree what was played, and it looks two plies down so the opponent's reply is
//! found too. Everything unreachable from the new root is dropped, which is what keeps
//! the flat `Vec`s from growing without bound over a game.

use std::collections::HashMap;

use crate::encode;
use crate::gamestate::GameState;
use crate::types::*;

pub const NO_NODE: u32 = u32::MAX;

/// Legacy fixed FPU (0.0 = neutral). Used when `fpu_reduction` is `None`.
pub const DEFAULT_FPU: f32 = 0.0;
/// Parent-relative FPU reduction (LC0 / KataGo / CrazyAra):
/// unvisited children receive `Q_parent - fpu_reduction * sqrt(visited_policy_mass)`.
pub const DEFAULT_FPU_REDUCTION: f32 = 0.25;
pub const DEFAULT_C_PUCT: f32 = 1.5;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Proven {
    Unknown,
    /// Side to move at this node has a forced checkmate win.
    Win,
    /// Side to move at this node is checkmated against best play.
    Loss,
}

#[derive(Clone, Copy)]
pub struct Config {
    pub c_puct: f32,
    pub fpu: f32,
    pub fpu_reduction: Option<f32>,
    pub use_solver: bool,
    pub use_eval_cache: bool,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            c_puct: DEFAULT_C_PUCT,
            fpu: DEFAULT_FPU,
            fpu_reduction: Some(DEFAULT_FPU_REDUCTION),
            use_solver: true,
            use_eval_cache: true,
        }
    }
}

#[derive(Clone, Copy)]
pub struct Edge {
    pub action: u32,
    pub mv: Move,
    pub prior: f32,
    pub child: u32,
}

pub struct Node {
    pub edge_start: u32,
    pub edge_len: u32,
    pub visits: u32,
    pub value_sum: f64,
    pub virtual_loss: u32,
    pub expanded: bool,
    pub pending: bool,
    /// Some(v) when the position is over: v is the result for the side to move here.
    pub terminal: Option<f32>,
    /// Exact game-theoretic mate verdict (path-independent, survives tree reuse).
    pub proven: Proven,
    /// Plies to mate when `proven != Unknown` (0 at checkmate).
    pub proven_ply: u16,
}

impl Node {
    fn new() -> Node {
        Node {
            edge_start: 0,
            edge_len: 0,
            visits: 0,
            value_sum: 0.0,
            virtual_loss: 0,
            expanded: false,
            pending: false,
            terminal: None,
            proven: Proven::Unknown,
            proven_ply: 0,
        }
    }
}

/// Key for the per-search transposition evaluation cache: everything `encode_position` reads.
type EvalCacheKey = (u64, u32, u8);

/// A leaf waiting for the network. `moves` is carried rather than recomputed: expanding
/// it later would otherwise mean walking back down to the position to regenerate them.
pub struct Pending {
    pub node: u32,
    pub path: Vec<u32>,
    pub moves: Vec<Move>,
    pub side: Color,
    pub cache_key: EvalCacheKey,
}

pub struct Mcts {
    root: GameState,
    scratch: GameState,
    pub nodes: Vec<Node>,
    pub edges: Vec<Edge>,
    pending: Vec<Pending>,
    eval_cache: HashMap<EvalCacheKey, (Vec<f32>, f32)>,
    cfg: Config,
    simulations: usize,
    cache_hits: usize,
}

impl Mcts {
    pub fn new(position: &GameState, cfg: Config) -> Mcts {
        let mut root = position.clone();
        // Pins where the game's history stops and the tree's begins, so a repetition
        // inside the tree is scored against the same rule the alpha-beta search uses.
        root.set_search_root();
        let scratch = root.clone();
        let mut tree = Mcts {
            root,
            scratch,
            nodes: vec![Node::new()],
            edges: Vec::new(),
            pending: Vec::new(),
            eval_cache: HashMap::new(),
            cfg,
            simulations: 0,
            cache_hits: 0,
        };
        // The root needs its terminal verdict like any other node. Only child nodes get
        // one during a descent, so without this a search started from a finished game
        // expands a node with no edges and every later descent selects out of an empty
        // range.
        let term = Self::terminal_value(&mut tree.scratch);
        tree.nodes[0].terminal = term;
        if term == Some(-1.0) {
            tree.nodes[0].proven = Proven::Loss;
            tree.nodes[0].proven_ply = 0;
        }
        tree
    }

    #[inline]
    fn cache_key(gs: &GameState) -> EvalCacheKey {
        (gs.hash, gs.ply, gs.repetition_count().min(3) as u8)
    }

    pub fn root_is_terminal(&self) -> bool {
        self.nodes[0].terminal.is_some()
    }

    pub fn root_is_proven(&self) -> bool {
        self.cfg.use_solver && self.nodes[0].proven != Proven::Unknown
    }

    pub fn simulations(&self) -> usize {
        self.simulations
    }

    pub fn cache_hits(&self) -> usize {
        self.cache_hits
    }

    pub fn pending_count(&self) -> usize {
        self.pending.len()
    }

    /// The result for the side to move, if this position is over. `None` if play continues.
    fn terminal_value(gs: &mut GameState) -> Option<f32> {
        if gs.get_legal_moves_vec().is_empty() {
            // Mated or stalemated: the side to move has lost or drawn, never won.
            return Some(if gs.side_to_move_in_check() { -1.0 } else { 0.0 });
        }
        if gs.is_terminal_draw() {
            return Some(0.0);
        }
        None
    }

    /// PUCT: argmax over Q + c_puct * P * sqrt(N_parent) / (1 + N_child),
    /// with parent-relative FPU reduction and MCTS-Solver mate steering.
    ///
    /// A child's statistics are in the *child's* frame, so Q as the parent sees it is
    /// their negation. Virtual loss is added to the child's visit count and to its score,
    /// which is a win for the child and therefore a loss for the parent doing the
    /// choosing -- exactly the discouragement it is there to provide.
    fn select(&self, node: u32) -> u32 {
        let n = &self.nodes[node as usize];
        debug_assert!(n.edge_len > 0, "selecting out of an expanded node with no moves");
        let start = n.edge_start;
        let end = start + n.edge_len;

        if self.cfg.use_solver {
            // 1. If any child is a proven loss for the opponent, we have a forced mate:
            //    pick the shortest mate (tie-break by visits).
            let mut win_edge: Option<(u32, u16, u32)> = None;
            let mut all_losing = true;
            let mut longest_loss: Option<(u32, u16, u32)> = None;

            for i in start..end {
                let e = &self.edges[i as usize];
                if e.child == NO_NODE {
                    all_losing = false;
                    continue;
                }
                let c = &self.nodes[e.child as usize];
                match c.proven {
                    Proven::Loss => {
                        let cand = (i, c.proven_ply, c.visits);
                        let better = match win_edge {
                            None => true,
                            Some((_, best_ply, best_v)) => {
                                cand.1 < best_ply || (cand.1 == best_ply && cand.2 > best_v)
                            }
                        };
                        if better {
                            win_edge = Some(cand);
                        }
                        all_losing = false;
                    }
                    Proven::Win => {
                        let cand = (i, c.proven_ply, c.visits);
                        let better = match longest_loss {
                            None => true,
                            Some((_, best_ply, best_v)) => {
                                cand.1 > best_ply || (cand.1 == best_ply && cand.2 > best_v)
                            }
                        };
                        if better {
                            longest_loss = Some(cand);
                        }
                    }
                    Proven::Unknown => {
                        all_losing = false;
                    }
                }
            }
            if let Some((idx, _, _)) = win_edge {
                return idx;
            }
            if all_losing {
                if let Some((idx, _, _)) = longest_loss {
                    return idx;
                }
            }
        }

        let parent_n = (n.visits + n.virtual_loss).max(1) as f32;
        let sqrt_parent = parent_n.sqrt();

        let unvisited_q = match self.cfg.fpu_reduction {
            Some(red) => {
                let q_parent = if n.visits > 0 {
                    (n.value_sum / n.visits as f64) as f32
                } else {
                    0.0
                };
                let mut visited_policy = 0.0f32;
                for i in start..end {
                    let e = &self.edges[i as usize];
                    if e.child != NO_NODE {
                        let c = &self.nodes[e.child as usize];
                        if c.visits + c.virtual_loss > 0 {
                            visited_policy += e.prior;
                        }
                    }
                }
                (q_parent - red * visited_policy.sqrt()).clamp(-1.0, 1.0)
            }
            None => self.cfg.fpu,
        };

        let mut best = start;
        let mut best_score = f32::NEG_INFINITY;

        for i in start..end {
            let e = &self.edges[i as usize];
            let (q, child_n) = if e.child == NO_NODE {
                (unvisited_q, 0u32)
            } else {
                let c = &self.nodes[e.child as usize];
                // Skip proven blunders (child is a forced win for opponent) since we
                // already know at least one non-losing move exists.
                if self.cfg.use_solver && c.proven == Proven::Win {
                    continue;
                }
                let visits = c.visits + c.virtual_loss;
                if visits == 0 {
                    (unvisited_q, 0)
                } else {
                    let w = c.value_sum + c.virtual_loss as f64;
                    (-(w / visits as f64) as f32, visits)
                }
            };
            let u = self.cfg.c_puct * e.prior * sqrt_parent / (1.0 + child_n as f32);
            let score = q + u;
            if score > best_score {
                best_score = score;
                best = i;
            }
        }
        best
    }

    fn backup(&mut self, path: &[u32], leaf_value: f32) {
        let mut v = leaf_value;
        let len = path.len();
        for idx in (0..len).rev() {
            let node = path[idx];
            {
                let n = &mut self.nodes[node as usize];
                n.visits += 1;
                n.value_sum += v as f64;
            }
            if self.cfg.use_solver && idx + 1 < len {
                let child = path[idx + 1];
                let (cp, cply) = {
                    let c = &self.nodes[child as usize];
                    (c.proven, c.proven_ply)
                };
                match cp {
                    Proven::Loss => {
                        let ply = cply.saturating_add(1);
                        let n = &mut self.nodes[node as usize];
                        if n.proven != Proven::Win || ply < n.proven_ply {
                            n.proven = Proven::Win;
                            n.proven_ply = ply;
                        }
                    }
                    Proven::Win => {
                        let (expanded, start, elen, cur_proven) = {
                            let n = &self.nodes[node as usize];
                            (n.expanded, n.edge_start, n.edge_len, n.proven)
                        };
                        if expanded && elen > 0 && cur_proven == Proven::Unknown {
                            let mut all_win = true;
                            let mut max_ply = 0u16;
                            for ei in start..start + elen {
                                let cidx = self.edges[ei as usize].child;
                                if cidx == NO_NODE {
                                    all_win = false;
                                    break;
                                }
                                let c = &self.nodes[cidx as usize];
                                if c.proven != Proven::Win {
                                    all_win = false;
                                    break;
                                }
                                if c.proven_ply > max_ply {
                                    max_ply = c.proven_ply;
                                }
                            }
                            if all_win {
                                let n = &mut self.nodes[node as usize];
                                n.proven = Proven::Loss;
                                n.proven_ply = max_ply.saturating_add(1);
                            }
                        }
                    }
                    Proven::Unknown => {}
                }
            }
            v = -v;
        }
        self.simulations += 1;
    }

    fn apply_virtual_loss(&mut self, path: &[u32]) {
        for &node in path {
            self.nodes[node as usize].virtual_loss += 1;
        }
    }

    fn clear_virtual_loss(&mut self, path: &[u32]) {
        for &node in path {
            let n = &mut self.nodes[node as usize];
            n.virtual_loss = n.virtual_loss.saturating_sub(1);
        }
    }

    /// Expand a node directly from cached normalized priors (same move order as `moves`).
    fn expand_from_cached(&mut self, node: u32, moves: &[Move], side: Color,
                          priors: &[f32]) -> bool {
        if priors.len() != moves.len() {
            return false;
        }
        let start = self.edges.len() as u32;
        for (&mv, &prior) in moves.iter().zip(priors.iter()) {
            let Some(action) = encode::move_to_index(mv, side) else {
                self.edges.truncate(start as usize);
                return false;
            };
            self.edges.push(Edge { action: action as u32, mv, prior, child: NO_NODE });
        }
        let n = &mut self.nodes[node as usize];
        n.edge_start = start;
        n.edge_len = moves.len() as u32;
        n.expanded = true;
        n.pending = false;
        true
    }

    /// Descend until `max_leaves` simulations have been collected or resolved in place
    /// (terminal verdicts, proven solver nodes, or transposition cache hits). Returns the
    /// encoded planes for leaves needing the network, in the order `expand` must answer them.
    pub fn collect(&mut self, max_leaves: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(max_leaves * encode::INPUT_SIZE);
        if self.root_is_terminal() || max_leaves == 0 {
            return out;
        }

        // Bound total work per call (both queued leaves and in-place resolutions) so we
        // never overshoot a simulation cap and never spin on a saturated tree.
        let mut sims_done = 0usize;
        let mut budget = max_leaves.saturating_mul(4) + 32;

        while self.pending.len() + sims_done < max_leaves && budget > 0 {
            budget -= 1;
            let mut path = vec![0u32];
            let mut node = 0u32;
            let mut depth = 0usize;
            let mut resolved: Option<f32> = None;

            loop {
                let current = &self.nodes[node as usize];
                if let Some(v) = current.terminal {
                    resolved = Some(v);
                    break;
                }
                if self.cfg.use_solver && node != 0 && current.proven != Proven::Unknown {
                    resolved = Some(if current.proven == Proven::Win { 1.0 } else { -1.0 });
                    break;
                }
                if current.pending {
                    // Another descent in this batch is already waiting on this leaf and
                    // virtual loss did not steer us away -- usually a node with very few
                    // children. Abandoning the descent is right: adding it twice would
                    // have the network answer the same question twice and would double
                    // count its backup.
                    break;
                }
                if !current.expanded {
                    break;
                }

                let edge_idx = self.select(node);
                let edge = self.edges[edge_idx as usize];
                self.scratch.make_ai_move(edge.mv);
                depth += 1;

                if edge.child == NO_NODE {
                    self.nodes.push(Node::new());
                    let fresh = (self.nodes.len() - 1) as u32;
                    self.edges[edge_idx as usize].child = fresh;
                    node = fresh;
                    path.push(node);
                    // A new node's terminal status is decided once, here, and never
                    // costs the network an evaluation.
                    let term = Self::terminal_value(&mut self.scratch);
                    self.nodes[node as usize].terminal = term;
                    if let Some(v) = term {
                        if v == -1.0 {
                            self.nodes[node as usize].proven = Proven::Loss;
                            self.nodes[node as usize].proven_ply = 0;
                        }
                        resolved = Some(v);
                    }
                    break;
                }
                node = edge.child;
                path.push(node);
            }

            let stalled = resolved.is_none() && self.nodes[node as usize].pending;

            if let Some(v) = resolved {
                self.backup(&path, v);
                sims_done += 1;
            } else if !stalled {
                let moves = self.scratch.get_legal_moves_vec();
                let side = self.scratch.current_turn;
                let key = Self::cache_key(&self.scratch);
                let cached = if self.cfg.use_eval_cache {
                    self.eval_cache.get(&key).cloned()
                } else {
                    None
                };
                if let Some((priors, val)) = cached {
                    if self.expand_from_cached(node, &moves, side, &priors) {
                        self.cache_hits += 1;
                        self.backup(&path, val);
                        sims_done += 1;
                    } else {
                        let at = out.len();
                        out.resize(at + encode::INPUT_SIZE, 0.0);
                        encode::encode_position_into(&self.scratch, &mut out[at..]);
                        self.nodes[node as usize].pending = true;
                        self.apply_virtual_loss(&path);
                        self.pending.push(Pending { node, path, moves, side, cache_key: key });
                    }
                } else {
                    let at = out.len();
                    out.resize(at + encode::INPUT_SIZE, 0.0);
                    encode::encode_position_into(&self.scratch, &mut out[at..]);
                    self.nodes[node as usize].pending = true;
                    self.apply_virtual_loss(&path);
                    self.pending.push(Pending { node, path, moves, side, cache_key: key });
                }
            }

            for _ in 0..depth {
                self.scratch.undo_ai_move();
            }

            if stalled {
                break;
            }
        }
        out
    }

    /// Answer the leaves from the last `collect`. `priors` is one row of
    /// `encode::ACTION_SPACE` per leaf, already masked and normalised over that
    /// position's legal actions; `values` is one scalar per leaf in its own frame.
    pub fn expand(&mut self, priors: &[f32], values: &[f32]) -> Result<(), String> {
        if values.len() != self.pending.len() {
            return Err(format!(
                "expand got {} values for {} pending leaves",
                values.len(),
                self.pending.len()
            ));
        }
        if priors.len() != self.pending.len() * encode::ACTION_SPACE {
            return Err(format!(
                "expand got {} priors, expected {} ({} leaves x {})",
                priors.len(),
                self.pending.len() * encode::ACTION_SPACE,
                self.pending.len(),
                encode::ACTION_SPACE
            ));
        }

        let batch: Vec<Pending> = std::mem::take(&mut self.pending);
        for (i, leaf) in batch.into_iter().enumerate() {
            let row = &priors[i * encode::ACTION_SPACE..(i + 1) * encode::ACTION_SPACE];
            let start = self.edges.len() as u32;
            let mut total = 0.0f32;

            for &mv in &leaf.moves {
                let action = encode::move_to_index(mv, leaf.side)
                    .ok_or_else(|| format!("legal move {:?} has no action index", mv))?;
                let prior = row[action].max(0.0);
                total += prior;
                self.edges.push(Edge { action: action as u32, mv, prior, child: NO_NODE });
            }

            // A uniform fallback rather than a panic: a network that has put no mass on
            // any legal move is wrong, but a search that divides by zero is worse.
            let len = leaf.moves.len() as u32;
            if total > 1e-8 {
                for e in &mut self.edges[start as usize..] {
                    e.prior /= total;
                }
            } else {
                let uniform = 1.0 / len as f32;
                for e in &mut self.edges[start as usize..] {
                    e.prior = uniform;
                }
            }

            if self.cfg.use_eval_cache {
                let norm: Vec<f32> = self.edges[start as usize..].iter().map(|e| e.prior).collect();
                self.eval_cache.insert(leaf.cache_key, (norm, values[i]));
            }

            {
                let n = &mut self.nodes[leaf.node as usize];
                n.edge_start = start;
                n.edge_len = len;
                n.expanded = true;
                n.pending = false;
            }

            self.clear_virtual_loss(&leaf.path);
            self.backup(&leaf.path, values[i]);
        }
        Ok(())
    }

    pub fn root_expanded(&self) -> bool {
        self.nodes[0].expanded
    }

    /// Visits standing at the root, whether from this search or banked by `advance_to`.
    /// `simulations()` counts only the ones this search paid for.
    pub fn root_total_visits(&self) -> u32 {
        self.nodes[0].visits
    }

    /// The root's priors, in the order `root_moves` reports them.
    pub fn root_priors(&self) -> Vec<f32> {
        let root = &self.nodes[0];
        (root.edge_start..root.edge_start + root.edge_len)
            .map(|i| self.edges[i as usize].prior)
            .collect()
    }

    /// Replace the root's priors, renormalising over them. This is where self-play mixes
    /// in its Dirichlet noise: on a fresh tree the alternative is to perturb the one
    /// evaluator call that sets them, which stops working the moment the root arrives
    /// already expanded from the previous move's tree.
    pub fn set_root_priors(&mut self, priors: &[f32]) -> Result<(), String> {
        let (start, len) = {
            let root = &self.nodes[0];
            (root.edge_start as usize, root.edge_len as usize)
        };
        if priors.len() != len {
            return Err(format!(
                "set_root_priors got {} priors for {} root moves",
                priors.len(),
                len
            ));
        }
        let total: f32 = priors.iter().map(|p| p.max(0.0)).sum();
        for (e, p) in self.edges[start..start + len].iter_mut().zip(priors) {
            e.prior = if total > 1e-8 { p.max(0.0) / total } else { 1.0 / len as f32 };
        }
        Ok(())
    }

    /// Abandon the leaves waiting on the network. Re-rooting between searches must not
    /// carry a `pending` flag or a virtual loss into the tree it keeps -- both would
    /// then never be cleared, and a node marked pending forever is a node no descent
    /// can ever pass through.
    fn drop_pending(&mut self) {
        let batch: Vec<Pending> = std::mem::take(&mut self.pending);
        for leaf in batch {
            self.nodes[leaf.node as usize].pending = false;
            self.clear_virtual_loss(&leaf.path);
        }
    }

    /// The node reached by playing `path` from the root, if some line of at most
    /// `max_depth` plies arrives at `target`. `self.scratch` is left at the root either
    /// way.
    fn find_target(&mut self, node: u32, depth: usize, max_depth: usize,
                   target: &GameState, path: &mut Vec<Move>) -> Option<u32> {
        // Hash and ply together: the hash carries the position (board, side, hands,
        // promotions) and nothing path-dependent, so a tree rooted at the same position
        // reached at a different ply would disagree with the caller about the ply limit.
        if self.scratch.hash == target.hash && self.scratch.ply == target.ply {
            return Some(node);
        }
        if depth >= max_depth {
            return None;
        }
        let n = &self.nodes[node as usize];
        let (start, len) = (n.edge_start, n.edge_len);
        for i in start..start + len {
            let edge = self.edges[i as usize];
            if edge.child == NO_NODE {
                continue;
            }
            self.scratch.make_ai_move(edge.mv);
            path.push(edge.mv);
            let found = self.find_target(edge.child, depth + 1, max_depth, target, path);
            self.scratch.undo_ai_move();
            if found.is_some() {
                return found;
            }
            path.pop();
        }
        None
    }

    /// Keep the subtree under `new_root` and renumber it into fresh flat `Vec`s.
    fn rebase(&mut self, new_root: u32) {
        let mut map = vec![NO_NODE; self.nodes.len()];
        let mut order = vec![new_root];
        map[new_root as usize] = 0;
        let mut i = 0;
        while i < order.len() {
            let old = order[i] as usize;
            i += 1;
            let n = &self.nodes[old];
            for k in n.edge_start..n.edge_start + n.edge_len {
                let c = self.edges[k as usize].child;
                if c != NO_NODE && map[c as usize] == NO_NODE {
                    map[c as usize] = order.len() as u32;
                    order.push(c);
                }
            }
        }

        let mut nodes = Vec::with_capacity(order.len());
        let mut edges = Vec::with_capacity(self.edges.len());
        for &old in &order {
            let n = &self.nodes[old as usize];
            let start = edges.len() as u32;
            for k in n.edge_start..n.edge_start + n.edge_len {
                let e = self.edges[k as usize];
                let child = if e.child == NO_NODE { NO_NODE } else { map[e.child as usize] };
                edges.push(Edge { action: e.action, mv: e.mv, prior: e.prior, child });
            }
            nodes.push(Node {
                edge_start: start,
                edge_len: n.edge_len,
                visits: n.visits,
                value_sum: n.value_sum,
                // Nothing is in flight: `drop_pending` ran before the walk.
                virtual_loss: 0,
                expanded: n.expanded,
                pending: false,
                terminal: n.terminal,
                proven: n.proven,
                proven_ply: n.proven_ply,
            });
        }
        self.nodes = nodes;
        self.edges = edges;
    }

    /// Re-root onto `target` if it lies at most `max_depth` plies below the current
    /// root, keeping that subtree's statistics. Returns how many plies were skipped, or
    /// `None` when the position is not in the tree and the caller must start a new one.
    ///
    /// A retained node's stored verdict stays correct across this: `terminal_value`
    /// reads only the rules (`is_terminal_draw`, which counts repetitions over the whole
    /// history), never the search's own root-relative draw rule, so moving the root down
    /// cannot change an answer already recorded. The new root's history *root* is pinned
    /// again, exactly as `new` does it, so a repetition inside the next search is scored
    /// against the position actually on the board.
    pub fn advance_to(&mut self, target: &GameState, max_depth: usize) -> Option<usize> {
        self.drop_pending();
        // Shallowest first. Two lines can transpose into the same position, and the one
        // the caller actually played is the shorter one -- taking a depth-2 transposition
        // over the depth-1 child would give the kept tree a history through moves the
        // game did not make. Depth-first over the whole range would do exactly that.
        let mut path = Vec::new();
        let mut found = None;
        for depth in 0..=max_depth {
            path.clear();
            found = self.find_target(0, 0, depth, target, &mut path);
            if found.is_some() {
                break;
            }
        }
        let found = found?;
        if path.is_empty() {
            return Some(0);
        }
        for &mv in &path {
            self.root.make_ai_move(mv);
        }
        self.root.set_search_root();
        self.scratch = self.root.clone();
        self.rebase(found);
        // Drop eval cache entries from plies we can no longer reach so memory stays bounded.
        let min_ply = self.root.ply;
        if self.eval_cache.len() > 200_000 {
            self.eval_cache.clear();
        } else {
            self.eval_cache.retain(|&(_, ply, _), _| ply >= min_ply);
        }
        // The budget the caller sets is work this search does, not work it inherited:
        // "400 simulations" has to mean the same thing on the first move of a game as on
        // the fortieth, or a measurement stops being one. `root_visits()` is the total.
        self.simulations = 0;
        Some(path.len())
    }

    /// (action index, visit count, mean value) for every root move, best first.
    pub fn root_stats(&self) -> Vec<(u32, u32, f32)> {
        let root = &self.nodes[0];
        let mut out = Vec::with_capacity(root.edge_len as usize);
        for i in root.edge_start..root.edge_start + root.edge_len {
            let e = &self.edges[i as usize];
            let (visits, q) = if e.child == NO_NODE {
                (0, 0.0)
            } else {
                let c = &self.nodes[e.child as usize];
                if c.visits == 0 {
                    (0, 0.0)
                } else {
                    (c.visits, -(c.value_sum / c.visits as f64) as f32)
                }
            };
            out.push((e.action, visits, q));
        }
        out.sort_by(|a, b| b.1.cmp(&a.1));
        out
    }

    pub fn root_moves(&self) -> Vec<(Move, u32)> {
        let root = &self.nodes[0];
        (root.edge_start..root.edge_start + root.edge_len)
            .map(|i| {
                let e = &self.edges[i as usize];
                let visits = if e.child == NO_NODE {
                    0
                } else {
                    self.nodes[e.child as usize].visits
                };
                (e.mv, visits)
            })
            .collect()
    }

    /// The best root move. With the solver enabled: shortest proven mate if one exists,
    /// otherwise the most-visited move that is not a proven loss (or longest resistance
    /// if every move is a proven loss). Without it: most-visited root move.
    pub fn best_move(&self) -> Option<Move> {
        let root = &self.nodes[0];
        if root.edge_len == 0 {
            return None;
        }
        if !self.cfg.use_solver {
            return self.root_moves().into_iter().max_by_key(|&(_, v)| v).map(|(m, _)| m);
        }

        let start = root.edge_start;
        let end = start + root.edge_len;
        let mut best_win: Option<(Move, u16, u32)> = None;
        let mut best_unknown: Option<(Move, u32)> = None;
        let mut best_loss: Option<(Move, u16, u32)> = None;

        for i in start..end {
            let e = &self.edges[i as usize];
            if e.child == NO_NODE {
                if best_unknown.is_none() {
                    best_unknown = Some((e.mv, 0));
                }
                continue;
            }
            let c = &self.nodes[e.child as usize];
            match c.proven {
                Proven::Loss => {
                    let cand = (e.mv, c.proven_ply, c.visits);
                    let better = match best_win {
                        None => true,
                        Some((_, bp, bv)) => cand.1 < bp || (cand.1 == bp && cand.2 > bv),
                    };
                    if better {
                        best_win = Some(cand);
                    }
                }
                Proven::Unknown => {
                    let better = match best_unknown {
                        None => true,
                        Some((_, bv)) => c.visits > bv,
                    };
                    if better {
                        best_unknown = Some((e.mv, c.visits));
                    }
                }
                Proven::Win => {
                    let cand = (e.mv, c.proven_ply, c.visits);
                    let better = match best_loss {
                        None => true,
                        Some((_, bp, bv)) => cand.1 > bp || (cand.1 == bp && cand.2 > bv),
                    };
                    if better {
                        best_loss = Some(cand);
                    }
                }
            }
        }
        if let Some((m, _, _)) = best_win {
            return Some(m);
        }
        if let Some((m, _)) = best_unknown {
            return Some(m);
        }
        best_loss.map(|(m, _, _)| m)
    }

    /// The root's own value, in the frame of the side to move there.
    pub fn root_value(&self) -> f32 {
        let root = &self.nodes[0];
        if self.cfg.use_solver {
            match root.proven {
                Proven::Win => return 1.0,
                Proven::Loss => return -1.0,
                Proven::Unknown => {}
            }
        }
        if root.visits == 0 {
            0.0
        } else {
            (root.value_sum / root.visits as f64) as f32
        }
    }

    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    pub fn root_position(&self) -> &GameState {
        &self.root
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fen;

    fn run_uniform(gs: &GameState, sims: usize, batch: usize, cfg: Config, val: f32) -> (Mcts, usize) {
        let mut tree = Mcts::new(gs, cfg);
        let mut gpu_evals = 0usize;
        while tree.simulations() < sims {
            let want = batch.min(sims - tree.simulations());
            let before = tree.simulations();
            let planes = tree.collect(want);
            let n = planes.len() / encode::INPUT_SIZE;
            if n > 0 {
                gpu_evals += n;
                let priors = vec![1.0f32 / encode::ACTION_SPACE as f32; n * encode::ACTION_SPACE];
                let values = vec![val; n];
                tree.expand(&priors, &values).unwrap();
            } else if tree.simulations() == before {
                break;
            }
        }
        (tree, gpu_evals)
    }

    #[test]
    fn solver_proves_mate_in_one_and_stops_querying_gpu() {
        let gs = fen::from_fen("k5/6/1K4/6/6/5R w").unwrap();
        let (tree, gpu_evals) = run_uniform(&gs, 300, 8, Config::default(), 0.0);
        assert!(tree.root_is_proven());
        assert_eq!(tree.nodes[0].proven, Proven::Win);
        assert_eq!(tree.nodes[0].proven_ply, 1);
        assert_eq!(tree.root_value(), 1.0);
        assert!(gpu_evals < 50, "solver should stop querying GPU once mate is found, got {}", gpu_evals);
        let mv = tree.best_move().unwrap();
        let mut after = gs.clone();
        after.make_ai_move(mv);
        assert!(after.get_legal_moves_vec().is_empty() && after.side_to_move_in_check());
    }

    #[test]
    fn fpu_reduction_focuses_on_defense_when_losing() {
        // With a negative parent value (-0.7), legacy FPU=0 makes every unvisited move look
        // +0.7 better than a visited move at -0.5. Parent-relative FPU reduction keeps
        // unvisited moves below -0.7, so the search focuses on the prior-favoured defense.
        let mut gs = GameState::new();
        gs.setup_initial_board();
        let mut tree = Mcts::new(&gs, Config::default());
        let planes = tree.collect(1);
        assert_eq!(planes.len(), encode::INPUT_SIZE);
        let moves = gs.get_legal_moves_vec();
        let fav_idx = encode::move_to_index(moves[0], gs.current_turn).unwrap();
        let mut priors = vec![0.001f32; encode::ACTION_SPACE];
        priors[fav_idx] = 0.8;
        tree.expand(&priors, &[-0.7]).unwrap();

        // First child descent picks fav_idx; give it child value +0.5 (so Q_parent = -0.5,
        // better than parent's -0.7!).
        let _ = tree.collect(1);
        let flat = vec![1.0f32 / encode::ACTION_SPACE as f32; encode::ACTION_SPACE];
        tree.expand(&flat, &[0.5]).unwrap();

        // Next selection under FPU reduction MUST revisit moves[0] (Q = -0.5 vs unvisited <= -0.7),
        // whereas legacy FPU=0 would immediately abandon moves[0] for an unvisited move at Q = 0.0.
        let next_edge = tree.select(0);
        assert_eq!(tree.edges[next_edge as usize].mv, moves[0]);
    }

    #[test]
    fn eval_cache_saves_gpu_calls_on_transpositions() {
        let mut gs = GameState::new();
        gs.setup_initial_board();
        let (tree_cached, evals_cached) = run_uniform(&gs, 600, 8, Config::default(), 0.0);
        let mut no_cache = Config::default();
        no_cache.use_eval_cache = false;
        let (_tree_uncached, evals_uncached) = run_uniform(&gs, 600, 8, no_cache, 0.0);
        assert_eq!(tree_cached.simulations(), 600);
        assert!(tree_cached.cache_hits() > 0, "expected transposition hits in 600 opening sims");
        assert!(evals_cached < evals_uncached,
            "cache should reduce GPU evals ({} vs {})", evals_cached, evals_uncached);
    }
}
