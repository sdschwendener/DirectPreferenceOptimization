use serde::{Deserialize, Serialize};

const VOCAB: usize = 257;
const END: usize = 256;
const WIDTH: usize = 32;

#[derive(Deserialize)]
pub struct Example {
    pub prompt: String,
    pub chosen: String,
    pub rejected: String,
}

#[derive(Clone, Serialize, Deserialize)]
pub struct Model {
    embedding: Vec<f64>,
    output: Vec<f64>,
    adapter: Option<Adapter>,
}

#[derive(Clone, Serialize, Deserialize)]
struct Adapter {
    rank: usize,
    down: Vec<f64>,
    up: Vec<f64>,
}

fn random_weights(size: usize) -> Vec<f64> {
    let mut state = 42_u64;
    (0..size)
        .map(|_| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            (f64::from((state >> 32) as u32) / f64::from(u32::MAX) - 0.5) * 0.5
        })
        .collect()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn softplus(x: f64) -> f64 {
    x.max(0.0) + (-x.abs()).exp().ln_1p()
}

impl Model {
    pub fn new() -> Self {
        let mut model = Self::zeros();
        model.embedding = random_weights(VOCAB * WIDTH);
        model.output = random_weights(VOCAB * WIDTH + WIDTH)[WIDTH..].to_vec();
        model
    }

    fn zeros() -> Self {
        Self {
            embedding: vec![0.0; VOCAB * WIDTH],
            output: vec![0.0; VOCAB * WIDTH],
            adapter: None,
        }
    }

    pub fn validate(&self) -> Result<(), &'static str> {
        let valid_weights = |weights: &[f64], size| {
            weights.len() == size && weights.iter().all(|weight| weight.is_finite())
        };
        if !valid_weights(&self.embedding, VOCAB * WIDTH)
            || !valid_weights(&self.output, VOCAB * WIDTH)
        {
            return Err("invalid base model weights");
        }
        if let Some(adapter) = &self.adapter {
            if !(1..=WIDTH).contains(&adapter.rank)
                || !valid_weights(&adapter.down, adapter.rank * WIDTH)
                || !valid_weights(&adapter.up, VOCAB * adapter.rank)
            {
                return Err("invalid LoRA weights");
            }
        }
        Ok(())
    }

    pub fn has_lora(&self) -> bool {
        self.adapter.is_some()
    }

    pub fn enable_lora(&mut self, rank: usize) -> Result<(), &'static str> {
        if !(1..=WIDTH).contains(&rank) || self.adapter.is_some() {
            return Err("LoRA requires a base checkpoint and a rank between 1 and 32");
        }
        self.adapter = Some(Adapter {
            rank,
            down: random_weights(rank * WIDTH),
            up: vec![0.0; VOCAB * rank],
        });
        Ok(())
    }

    fn zero_gradient(&self) -> Self {
        if let Some(adapter) = &self.adapter {
            Self {
                embedding: Vec::new(),
                output: Vec::new(),
                adapter: Some(Adapter {
                    rank: adapter.rank,
                    down: vec![0.0; adapter.down.len()],
                    up: vec![0.0; adapter.up.len()],
                }),
            }
        } else {
            Self::zeros()
        }
    }

    fn apply_gradient(&mut self, gradient: &Self, step: f64) {
        let update = |weights: &mut [f64], derivatives: &[f64]| {
            for (weight, derivative) in weights.iter_mut().zip(derivatives) {
                *weight -= step * derivative;
            }
        };
        update(&mut self.embedding, &gradient.embedding);
        update(&mut self.output, &gradient.output);
        if let (Some(adapter), Some(grad)) = (&mut self.adapter, &gradient.adapter) {
            update(&mut adapter.down, &grad.down);
            update(&mut adapter.up, &grad.up);
        }
    }

    // Condition on the whole prefix through a running mean and on its final token.
    // An initial boundary token makes the empty prefix well-defined.
    fn sequence(&self, prompt: &str, answer: &str, mut gradient: Option<(&mut Self, f64)>) -> f64 {
        let embedding = |token| &self.embedding[token * WIDTH..(token + 1) * WIDTH];
        let mut sum = [0.0; WIDTH];
        let mut counts = [0_u64; VOCAB];
        let mut last = END;
        let mut length = 0.0;
        let mut log_probability = 0.0;
        for (pos, next) in prompt
            .bytes()
            .chain(answer.bytes())
            .map(usize::from)
            .chain(std::iter::once(END))
            .enumerate()
        {
            length += 1.0;
            counts[last] += 1;
            for (total, &value) in sum.iter_mut().zip(embedding(last)) {
                *total += value;
            }
            if pos >= prompt.len() {
                let hidden: Vec<f64> = sum
                    .iter()
                    .zip(embedding(last))
                    .map(|(total, previous)| (total / length + previous).tanh())
                    .collect();
                let mut logits: Vec<f64> = self
                    .output
                    .chunks_exact(WIDTH)
                    .map(|row| dot(row, &hidden))
                    .collect();
                let projection = self.adapter.as_ref().map(|adapter| {
                    let projected: Vec<_> = adapter
                        .down
                        .chunks_exact(WIDTH)
                        .map(|row| dot(row, &hidden))
                        .collect();
                    // LoRA alpha equals rank, so alpha / rank is one.
                    for (logit, row) in logits.iter_mut().zip(adapter.up.chunks_exact(adapter.rank))
                    {
                        *logit += dot(row, &projected);
                    }
                    projected
                });
                let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let normalizer: f64 = logits.iter().map(|value| (value - max).exp()).sum();
                log_probability += (logits[next] - max) - normalizer.ln();

                if let Some((grad, scale)) = gradient.as_mut() {
                    for (token, logit) in logits.iter_mut().enumerate() {
                        *logit = *scale
                            * (f64::from(u8::from(token == next))
                                - (*logit - max).exp() / normalizer);
                    }
                    if let (Some(adapter), Some(projected), Some(derivative)) =
                        (&self.adapter, projection, &mut grad.adapter)
                    {
                        let mut down_delta = vec![0.0; adapter.rank];
                        for (token, delta) in logits.into_iter().enumerate() {
                            for k in 0..adapter.rank {
                                let index = token * adapter.rank + k;
                                derivative.up[index] += delta * projected[k];
                                down_delta[k] += delta * adapter.up[index];
                            }
                        }
                        for (row, delta) in derivative.down.chunks_exact_mut(WIDTH).zip(down_delta)
                        {
                            for (weight, activation) in row.iter_mut().zip(&hidden) {
                                *weight += delta * activation;
                            }
                        }
                    } else {
                        let mut hidden_delta = [0.0; WIDTH];
                        for (token, delta) in logits.into_iter().enumerate() {
                            for (i, activation) in hidden.iter().enumerate() {
                                let index = token * WIDTH + i;
                                grad.output[index] += delta * activation;
                                hidden_delta[i] += delta * self.output[index];
                            }
                        }
                        for (delta, value) in hidden_delta.iter_mut().zip(hidden) {
                            *delta *= 1.0 - value * value;
                        }
                        for (token, &count) in
                            counts.iter().enumerate().filter(|(_, count)| **count > 0)
                        {
                            let factor = count as f64 / length + f64::from(u8::from(token == last));
                            for (weight, delta) in grad.embedding
                                [token * WIDTH..(token + 1) * WIDTH]
                                .iter_mut()
                                .zip(hidden_delta)
                            {
                                *weight += factor * delta;
                            }
                        }
                    }
                }
            }
            last = next;
        }
        log_probability
    }

    pub fn score(&self, prompt: &str, completion: &str) -> f64 {
        self.sequence(prompt, completion, None)
    }

    pub fn supervised_step(&mut self, example: &Example, rate: f64) -> f64 {
        let mut gradient = self.zero_gradient();
        let loss = -self.sequence(
            &example.prompt,
            &example.chosen,
            Some((&mut gradient, -1.0)),
        );
        self.apply_gradient(&gradient, rate);
        loss
    }

    pub fn margin(&self, example: &Example) -> f64 {
        self.score(&example.prompt, &example.chosen)
            - self.score(&example.prompt, &example.rejected)
    }

    pub fn dpo_step(
        &mut self,
        example: &Example,
        reference_margin: f64,
        beta: f64,
        rate: f64,
    ) -> f64 {
        let logit = beta * (self.margin(example) - reference_margin);
        let scale = -beta * (-softplus(logit)).exp();
        let mut gradient = self.zero_gradient();
        self.sequence(
            &example.prompt,
            &example.chosen,
            Some((&mut gradient, scale)),
        );
        self.sequence(
            &example.prompt,
            &example.rejected,
            Some((&mut gradient, -scale)),
        );
        self.apply_gradient(&gradient, rate);
        softplus(-logit)
    }
}

impl Default for Model {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn example() -> Example {
        Example {
            prompt: "2 + 2 = ".into(),
            chosen: "4".into(),
            rejected: "5".into(),
        }
    }

    #[test]
    fn supervised_step_increases_completion_likelihood() {
        let mut model = Model::new();
        let pair = example();
        let initial = model.score(&pair.prompt, &pair.chosen);
        model.supervised_step(&pair, 0.05);
        assert!(model.score(&pair.prompt, &pair.chosen) > initial);
    }

    #[test]
    fn dpo_increases_preference_with_full_weights_and_lora() {
        let reference = Model::new();
        let pair = example();
        let baseline = reference.margin(&pair);
        for rank in [None, Some(4)] {
            let mut policy = reference.clone();
            if let Some(rank) = rank {
                policy.enable_lora(rank).unwrap();
            }
            assert_eq!(policy.margin(&pair), baseline);
            let start = policy.dpo_step(&pair, baseline, 0.1, 0.1);
            assert!((start - std::f64::consts::LN_2).abs() < 1e-12);
            for _ in 0..20 {
                assert!(policy.dpo_step(&pair, baseline, 0.1, 0.1) < start);
            }
            assert!(policy.margin(&pair) > baseline);
            if let Some(adapter) = policy.adapter {
                assert_eq!(policy.embedding, reference.embedding);
                assert_eq!(policy.output, reference.output);
                assert_ne!(adapter.down, random_weights(adapter.rank * WIDTH));
                assert!(adapter.up.iter().any(|&weight| weight != 0.0));
            } else {
                assert_ne!(policy.embedding, reference.embedding);
                assert_ne!(policy.output, reference.output);
            }
        }
    }

    #[test]
    fn softplus_remains_finite_for_extreme_logits() {
        assert_eq!(softplus(-1000.0), 0.0);
        assert_eq!(softplus(1000.0), 1000.0);
    }
}
