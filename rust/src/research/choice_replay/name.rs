use super::{GateError, best, is_sha256_hex, stable_softmax};
use crate::{mapping::neumaier_sum, native::hash};
use serde::{Deserialize, Serialize};

mod geometry;
use geometry::projection;

const WIDTH: usize = 6656;
const CUT: f64 = 1.3853509161249085;
const OFFSET: f64 = 0.45;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Weights {
    active: [Vec<f64>; 8],
    #[serde(rename = "final")]
    final_: Vec<f64>,
    mix: Vec<f64>,
    unclear: Vec<f64>,
    mix_mean: [f64; 9],
    mix_scale: [f64; 9],
    mix_weights: [[f64; 3]; 10],
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Model {
    format: String,
    model_sha256: String,
    runtime_bundle_sha256: String,
    capture_sha256: String,
    fit_sha256: String,
    arrays_sha256: String,
    cut: f64,
    offset: f64,
    params: Weights,
}

pub struct NameHead(Model);

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Evidence {
    model_sha256: String,
    runtime_bundle_sha256: String,
    capture_sha256: String,
    prompt_sha256: String,
    prompt_tokens: u32,
    generated_tokens: u32,
    reused_tokens: u32,
    label_token_ids: Vec<u32>,
    positions: Vec<u32>,
    lengths: Vec<[u32; 2]>,
    logits: Vec<f64>,
    states: Vec<Vec<f32>>,
    last: Vec<f32>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NameBinding {
    pub record_sha256: String,
    pub prompt_sha256: String,
    pub prompt_tokens: u32,
}

#[derive(Debug, Serialize)]
pub struct NameScore {
    pub rank_probabilities: Vec<f64>,
    pub active: String,
    pub correct: f64,
    pub swap: f64,
    pub unclear: f64,
    pub priority: f64,
    pub display: Option<String>,
}

fn invalid() -> GateError {
    GateError::invalid("invalid or unbound offline Name readout")
}

impl Weights {
    fn valid(&self) -> bool {
        self.active.iter().all(|v| v.len() == WIDTH)
            && self.final_.len() == WIDTH
            && self.mix.len() == WIDTH + 7
            && self.unclear.len() == WIDTH + 4
            && self.mix_scale.iter().all(|&x| x > 0.)
            && self
                .active
                .iter()
                .flatten()
                .chain(&self.final_)
                .chain(&self.mix)
                .chain(&self.unclear)
                .chain(&self.mix_mean)
                .chain(&self.mix_scale)
                .chain(self.mix_weights.iter().flatten())
                .all(|v| v.is_finite())
    }
}

impl Evidence {
    fn valid(&self, model: &Model, expected: &NameBinding) -> bool {
        let n = self.lengths.len();
        (2..=8).contains(&n)
            && self.model_sha256 == model.model_sha256
            && self.runtime_bundle_sha256 == model.runtime_bundle_sha256
            && self.capture_sha256 == model.capture_sha256
            && self.prompt_sha256 == expected.prompt_sha256
            && is_sha256_hex(&self.prompt_sha256)
            && self.prompt_tokens > 0
            && self.prompt_tokens == expected.prompt_tokens
            && self.generated_tokens == 0
            && self.reused_tokens == 0
            && self.label_token_ids.iter().copied().eq(45..=45 + n as u32)
            && self.positions.len() == n + 2
            && self.positions[n + 1] == self.prompt_tokens - 1
            && self.positions.windows(2).all(|p| p[0] < p[1])
            && self.lengths.iter().all(|&[chars, words]| {
                (1..=32).contains(&chars) && (1..=6).contains(&words) && chars >= 2 * words - 1
            })
            && self.logits.len() == n + 1
            && self.logits.iter().all(|x| x.is_finite())
            && self.states.len() == n
            && self.states.iter().chain([&self.last]).all(|row| {
                row.len() == WIDTH
                    && row.iter().any(|&x| x != 0.)
                    && row.iter().all(|x| x.is_finite())
            })
    }
}

impl NameHead {
    pub fn open(bytes: &[u8], expected_sha256: &str) -> Result<Self, GateError> {
        if bytes.len() > 2_097_152 || hash(bytes) != expected_sha256 {
            return Err(invalid());
        }
        let head: Model = serde_json::from_slice(bytes).map_err(|_| invalid())?;
        if head.format != "glimmer-phrase-reader-v1"
            || ![
                &head.model_sha256,
                &head.runtime_bundle_sha256,
                &head.capture_sha256,
                &head.fit_sha256,
                &head.arrays_sha256,
            ]
            .iter()
            .all(|v| is_sha256_hex(v))
            || head.cut != CUT
            || head.offset != OFFSET
            || !head.params.valid()
        {
            return Err(invalid());
        }
        Ok(Self(head))
    }

    pub fn replay(&self, bytes: &[u8], expected: &NameBinding) -> Result<NameScore, GateError> {
        if bytes.len() > 2_097_152 || hash(bytes) != expected.record_sha256 {
            return Err(invalid());
        }
        let row: Evidence = serde_json::from_slice(bytes).map_err(|_| invalid())?;
        if !row.valid(&self.0, expected) {
            return Err(invalid());
        }
        self.0.params.predict(&row)
    }
}

fn logp(x: f64) -> f64 {
    x.max(1e-30).ln()
}

fn entropy(p: &[f64]) -> f64 {
    -neumaier_sum(p.iter().map(|&x| x * logp(x)))
}

impl Weights {
    fn predict(&self, row: &Evidence) -> Result<NameScore, GateError> {
        let n = row.lengths.len();
        let stock = stable_softmax(&row.logits)?;
        let (mut logits, last) = projection(self, row)?;
        let mean = neumaier_sum(row.logits.iter().copied()) / (n + 1) as f64;
        for (j, v) in logits.iter_mut().enumerate() {
            let [chars, words] = row.lengths[j];
            *v += self.mix[0] * (row.logits[j] - mean)
                + self.mix[1] * f64::from(chars) / 32.
                + self.mix[2] * f64::from(words) / 6.;
        }
        let rank = stable_softmax(&logits)?;
        let k = (n as f64).ln();
        let odds = stock[n].max(1e-12).ln() - (1. - stock[n]).max(1e-12).ln();
        let u = self.unclear[0]
            + odds * self.unclear[1]
            + entropy(&stock) * self.unclear[2]
            + k * self.unclear[3]
            + last;
        let j = best(&rank);
        let runner = rank
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != j)
            .map(|(_, p)| *p)
            .fold(0., f64::max);
        let gap = logp(rank[j]) - logp(runner);
        let later = f64::from(j != 0);
        let features = [
            gap,
            stock[j] - 1. / n as f64,
            f64::from(j == best(&stock[..n])),
            k,
            entropy(&rank) / k,
            u,
            logp(rank[j]) - logp(rank[0]),
            later,
            later * gap,
        ];
        let mut outcome = self.mix_weights[0];
        for (i, x) in features.iter().enumerate() {
            let z = (x - self.mix_mean[i]) / self.mix_scale[i];
            for (v, w) in outcome.iter_mut().zip(self.mix_weights[i + 1]) {
                *v += z * w;
            }
        }
        let p = stable_softmax(&outcome)?;
        let priority = 2. * p[0] - p[2] + OFFSET * later;
        let active = format!("c{}", j + 1);
        Ok(NameScore {
            correct: p[0],
            swap: p[1],
            unclear: p[2],
            priority,
            display: (priority > CUT).then(|| active.clone()),
            active,
            rank_probabilities: rank,
        })
    }
}

#[cfg(test)]
mod tests;
