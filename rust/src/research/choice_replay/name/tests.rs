use super::*;
use serde_json::{Value, json};

fn scalar(i: usize, m: usize) -> f64 {
    (((i * (m + 5) + 3 * m) % 47) as f64 - 23.) / 32.
}
fn series(n: usize, m: usize) -> Vec<f64> {
    (0..n).map(|i| scalar(i, m)).collect()
}
fn model() -> Value {
    let mut mix = vec![0.5, 0.125, -0.5];
    mix.extend(series(WIDTH, 11));
    mix.extend([0.375, -0.75, 1.5, 0.5]);
    let mut unclear = vec![-0.5, 0.25, 0.5, -0.25];
    unclear.extend(series(WIDTH, 12));
    let mut weights = (0..10)
        .map(|i| [3, 12, 19].map(|m| 1.5 * scalar(i, m)))
        .collect::<Vec<_>>();
    weights[0][0] += 5.;
    json!({
        "format":"glimmer-phrase-reader-v1",
        "model_sha256":"a".repeat(64),
        "runtime_bundle_sha256":"b".repeat(64),
        "capture_sha256":"c".repeat(64),
        "fit_sha256":"d".repeat(64),
        "arrays_sha256":"e".repeat(64),
        "cut":CUT,"offset":OFFSET,
        "params":{
            "active":(1..=8).map(|j|series(WIDTH,j)).collect::<Vec<_>>(),
            "final":series(WIDTH,10),"mix":mix,"unclear":unclear,
            "mix_mean":(0..9).map(|j|j as f64/8.).collect::<Vec<_>>(),
            "mix_scale":(1..=9).map(|j|j as f64/4.).collect::<Vec<_>>(),
            "mix_weights":weights
        }
    })
}

fn to_bytes(v: &Value) -> Vec<u8> {
    serde_json::to_vec(v).unwrap()
}
fn open(v: &Value) -> Result<NameHead, GateError> {
    let b = to_bytes(v);
    NameHead::open(&b, &hash(&b))
}

fn row(r: usize) -> Value {
    let k = 2 + r % 7;
    let mut positions = (0..=k).map(|j| 100 + 8 * j).collect::<Vec<_>>();
    positions.push(199);
    let mut states = vec![];
    for j in 0..k {
        states.push(
            (0..WIDTH)
                .map(|i| (((i * (j + 3) + 3 * r + 13 * j) % 59) as f32 - 29.) / 16.)
                .collect::<Vec<_>>(),
        );
    }
    json!({
        "model_sha256":"a".repeat(64),
        "runtime_bundle_sha256":"b".repeat(64),
        "capture_sha256":"c".repeat(64),
        "prompt_sha256":"f".repeat(64),
        "prompt_tokens":200,"generated_tokens":0,"reused_tokens":0,
        "label_token_ids":(45..=45+k).collect::<Vec<_>>(),
        "positions":positions,"states":states,
        "lengths":(0..k).map(|j| [j+1+2*(j%3),1+j%3]).collect::<Vec<_>>(),
        "logits":(0..=k).map(|j|((((j+5)*(r+6))%31) as f64-15.)/8.).collect::<Vec<_>>(),
        "last":(0..WIDTH).map(|i|(((i*(r+2)+r*3)%37) as f32-18.)/16.).collect::<Vec<_>>()
    })
}

fn pin(bytes: &[u8]) -> NameBinding {
    NameBinding {
        record_sha256: hash(bytes),
        prompt_sha256: "f".repeat(64),
        prompt_tokens: 200,
    }
}

#[test]
fn reproduce_all_numpy_rank_and_outcome_scores() {
    let head = open(&model()).unwrap();
    let mut lines = vec![];
    let mut counts = [0; 3];
    for i in 0..28 {
        let bytes = to_bytes(&row(i));
        let p = head.replay(&bytes, &pin(&bytes)).unwrap();
        let n = p.rank_probabilities.len();
        let j = best(&p.rank_probabilities);
        assert_eq!(p.active, format!("c{}", j + 1));
        let a = if let Some(display) = p.display {
            assert_eq!(display, p.active);
            counts[usize::from(j > 0)] += 1;
            j
        } else {
            counts[2] += 1;
            n
        };
        let values = p
            .rank_probabilities
            .iter()
            .copied()
            .chain([p.correct, p.swap, p.unclear, p.priority])
            .map(|x| ((x * 1e8).round() as i64).to_string())
            .collect::<Vec<_>>()
            .join(",");
        lines.push(format!("{values}:{j}:{a}"));
    }
    assert_eq!(counts, [4, 16, 8]);
    assert_eq!(
        hash(lines.join("\n")),
        "11bbcbbe73523cccc5560c5c040cbb6f48c0a4adf2a850c1a4215ef935f56e78"
    );
}

#[test]
fn require_pins_and_the_exact_capture_layout() {
    let head = open(&model()).unwrap();
    let mut v = row(0);
    let bytes = to_bytes(&v);
    let expected = pin(&bytes);
    assert!(
        head.replay(&[&bytes[..], b" "].concat(), &expected)
            .is_err()
    );
    for (key, value) in [
        ("model_sha256", json!("1".repeat(64))),
        ("capture_sha256", json!("2".repeat(64))),
        ("runtime_bundle_sha256", json!("3".repeat(64))),
        ("prompt_sha256", json!("4".repeat(64))),
        ("prompt_tokens", json!(0)),
        ("reused_tokens", json!(1)),
        ("generated_tokens", json!(1)),
        ("positions", json!([30, 30, 80, 199])),
        ("positions", json!([30, 50, 80, 201])),
        ("label_token_ids", json!([46, 45, 47])),
        ("logits", json!([0., 1.])),
        ("lengths", json!([[2, 4], [4, 1]])),
        ("last", json!(vec![0.; WIDTH])),
        ("states", json!([])),
    ] {
        let old = std::mem::replace(&mut v[key], value);
        let damaged = to_bytes(&v);
        assert!(head.replay(&damaged, &pin(&damaged)).is_err(), "{key}");
        v[key] = old;
    }
    v["states"][0] = json!([1.]);
    let damaged = to_bytes(&v);
    assert!(head.replay(&damaged, &pin(&damaged)).is_err());
}

#[test]
fn reject_untrusted_or_inconsistent_parameters() {
    let mut v = model();
    assert!(NameHead::open(&to_bytes(&v), &"9".repeat(64)).is_err());
    v["cut"] = json!(1.);
    assert!(open(&v).is_err());
    v["cut"] = json!(CUT);
    v["params"]["mix_scale"][0] = json!(0.);
    assert!(open(&v).is_err());
    v["params"]["mix_scale"][0] = json!(1.);
    v["params"]["active"][7] = json!([]);
    assert!(open(&v).is_err());
}
