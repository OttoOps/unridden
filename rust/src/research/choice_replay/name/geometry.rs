use super::{Evidence, GateError, Weights, neumaier_sum, stable_softmax};

fn dot(x: &[f64], y: &[f64]) -> f64 {
    neumaier_sum(x.iter().zip(y).map(|(x, y)| x * y))
}

fn norm(x: &[f64]) -> f64 {
    dot(x, x).sqrt().max(1e-10)
}

fn center(x: &[f32], mu: &[f64]) -> Vec<f64> {
    x.iter().zip(mu).map(|(&x, m)| f64::from(x) - m).collect()
}

fn cosine(x: &[f64], y: &[f64]) -> f64 {
    dot(x, y) / (norm(x) * norm(y))
}

fn rival(i: usize, h: &[Vec<f64>], z: &[f64]) -> Result<Vec<f64>, GateError> {
    if h.len() == 2 {
        return Ok(h[1 - i].clone());
    }
    let others = z
        .iter()
        .enumerate()
        .filter(|(j, _)| *j != i)
        .map(|(_, v)| *v)
        .collect::<Vec<_>>();
    let weights = stable_softmax(&others)?;
    let mut avg = vec![0.; h[i].len()];
    for ((_, vec), p) in h.iter().enumerate().filter(|(j, _)| *j != i).zip(weights) {
        for (v, x) in avg.iter_mut().zip(vec) {
            *v += x * p;
        }
    }
    Ok(avg)
}

pub(super) fn projection(head: &Weights, row: &Evidence) -> Result<(Vec<f64>, f64), GateError> {
    let last = center(&row.last, &head.final_);
    let states = row
        .states
        .iter()
        .zip(&head.active)
        .map(|(v, mu)| center(v, mu))
        .collect::<Vec<_>>();
    let n = states.len();
    let k = n as f64;
    let (direction, geo) = head.mix[3..].split_at(last.len());
    let mut logits = Vec::with_capacity(n);
    let mut lengths = Vec::with_capacity(n);
    for (i, h) in states.iter().enumerate() {
        let other = rival(i, &states, &row.logits[..n])?;
        let diff = h.iter().zip(&other).map(|(v, w)| v - w).collect::<Vec<_>>();
        let len = dot(&diff, &diff).sqrt();
        lengths.push(len);
        let near = states
            .iter()
            .enumerate()
            .filter(|(j, _)| *j != i)
            .map(|(_, v)| cosine(h, v))
            .fold(f64::NEG_INFINITY, f64::max);
        let score = dot(&diff, direction) / len.max(1e-10);
        logits.push(
            score + 0.5 * (near * geo[0] + cosine(h, &other) * geo[1] + cosine(h, &last) * geo[2]),
        );
    }
    let mean = neumaier_sum(lengths.iter().copied()) / k;
    let dev = (neumaier_sum(lengths.iter().map(|v| (v - mean).powi(2))) / k)
        .sqrt()
        .max(1e-10);
    let shift = neumaier_sum(logits.iter().copied()) / k;
    for (x, length) in logits.iter_mut().zip(lengths) {
        *x += 0.5 * geo[3] * (length - mean) / dev - shift;
    }
    Ok((logits, dot(&last, &head.unclear[4..]) / norm(&last)))
}
