//! Corrective superposition: what passes through, what is smoothed, and that it always lands on
//! the raw target.

use so101_impedance_ctrl::superpose::{min_jerk, Superposer};

const MS: u64 = 1_000_000;

fn sp(threshold: f32, duration_ms: f32) -> Superposer {
    Superposer::new([threshold; 6], duration_ms / 1000.0)
}

fn all(v: f32) -> [f32; 6] {
    [v; 6]
}

#[test]
fn min_jerk_has_its_endpoints_and_midpoint() {
    assert_eq!(min_jerk(0.0), 0.0);
    assert!((min_jerk(1.0) - 1.0).abs() < 1e-6);
    assert!((min_jerk(0.5) - 0.5).abs() < 1e-6);
    assert_eq!(min_jerk(-1.0), 0.0);
    assert!((min_jerk(2.0) - 1.0).abs() < 1e-6);
}

#[test]
fn increments_within_threshold_pass_straight_through() {
    let mut s = sp(10.0, 200.0);
    assert_eq!(s.target(all(1000.0), 1, 0), all(1000.0));
    // A steady stream of 10-count steps, as a teleoperating human would produce.
    for k in 1..20u64 {
        let raw = all(1000.0 + 10.0 * k as f32);
        assert_eq!(s.target(raw, 1 + k, k * 33 * MS), raw, "sample {k}");
    }
}

#[test]
fn a_jump_is_stepped_up_to_the_threshold_then_added_in_and_lands_on_the_target() {
    let mut s = sp(10.0, 200.0);
    s.target(all(1000.0), 1, 0);
    // Jump by 110: 10 passes now, 100 is withheld and released over 200 ms.
    let t0 = 100 * MS;
    let first = s.target(all(1110.0), 2, t0);
    assert!((first[0] - 1010.0).abs() < 1e-3, "got {}", first[0]);
    let mid = s.target(all(1110.0), 2, t0 + 100 * MS);
    assert!(
        (mid[0] - 1060.0).abs() < 1e-2,
        "halfway by min-jerk symmetry, got {}",
        mid[0]
    );
    let end = s.target(all(1110.0), 2, t0 + 200 * MS);
    assert!((end[0] - 1110.0).abs() < 1e-3, "got {}", end[0]);
    // Monotone on the way: a min-jerk profile never overshoots.
    let mut prev = first[0];
    for ms in (5..=200).step_by(5) {
        let v = s.target(all(1110.0), 2, t0 + ms * MS)[0];
        assert!(v >= prev - 1e-3, "went back at {ms} ms: {prev} -> {v}");
        prev = v;
    }
}

#[test]
fn the_same_sample_seen_on_many_ticks_is_judged_once() {
    let mut s = sp(10.0, 200.0);
    s.target(all(1000.0), 1, 0);
    // 400 Hz ticks re-read one 30 Hz sample many times; only its arrival counts.
    for tick in 0..13u64 {
        s.target(all(1110.0), 2, tick * 2_500_000);
    }
    let end = s.target(all(1110.0), 2, 400 * MS);
    assert!((end[0] - 1110.0).abs() < 1e-3, "got {}", end[0]);
}

#[test]
fn opposite_jumps_superpose_and_cancel() {
    let mut s = sp(0.0, 200.0);
    s.target(all(1000.0), 1, 0);
    s.target(all(1100.0), 2, 10 * MS);
    // Straight back before the first correction finished: the two cancel, the arm is not driven
    // out to 1100 first.
    let back = s.target(all(1000.0), 3, 20 * MS);
    assert!(back[0] > 999.0 && back[0] < 1001.0, "got {}", back[0]);
    let end = s.target(all(1000.0), 3, 400 * MS);
    assert!((end[0] - 1000.0).abs() < 1e-3);
}

#[test]
fn a_jump_across_the_encoder_seam_takes_the_short_way() {
    let mut s = sp(10.0, 200.0);
    s.target(all(4090.0), 1, 0);
    // 4090 -> 20 is +26 counts across the seam, not -4070.
    let first = s.target(all(20.0), 2, 0);
    assert!(
        (first[0] - 4.0).abs() < 1e-3,
        "4090 + 10 wrapped, got {}",
        first[0]
    );
    let end = s.target(all(20.0), 2, 300 * MS);
    assert!((end[0] - 20.0).abs() < 1e-3, "got {}", end[0]);
}

#[test]
fn reset_takes_the_next_sample_as_it_stands() {
    let mut s = sp(10.0, 200.0);
    s.target(all(1000.0), 1, 0);
    s.target(all(2000.0), 2, MS);
    s.reset();
    assert_eq!(s.target(all(3000.0), 3, 2 * MS), all(3000.0));
}

#[test]
fn a_full_set_of_corrections_folds_instead_of_stepping() {
    let mut s = sp(0.0, 10_000.0);
    s.target(all(1000.0), 1, 0);
    // More jumps than slots, all still in flight: nothing may be stepped in.
    for k in 1..=40u64 {
        let raw = all(1000.0 + 10.0 * k as f32);
        let out = s.target(raw, 1 + k, k * MS);
        assert!(out[0] < 1010.0, "sample {k} stepped to {}", out[0]);
    }
    let end = s.target(all(1400.0), 41, 20_000 * MS);
    assert!((end[0] - 1400.0).abs() < 1e-2, "got {}", end[0]);
}

#[test]
fn per_joint_thresholds_are_independent() {
    let mut s = Superposer::new([0.0, 1000.0, 0.0, 0.0, 0.0, 0.0], 0.2);
    s.target(all(1000.0), 1, 0);
    let out = s.target(all(1100.0), 2, 0);
    assert!((out[0] - 1000.0).abs() < 1e-3);
    assert_eq!(out[1], 1100.0, "joint 1's threshold covers the jump");
}
