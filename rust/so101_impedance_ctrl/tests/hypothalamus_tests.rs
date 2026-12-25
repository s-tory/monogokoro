use so101_impedance_ctrl::hypothalamus::{
    led_byte, parse_rest_pose, parse_thresholds, Hypothalamus, Retreat, RetreatPhase, Stage, ARM,
    RETREAT_NS, WINDOW,
};

// Made-up voltages: they exercise the logic and are not this pack's thresholds.
fn hypo() -> Hypothalamus {
    Hypothalamus::new([7.0, 6.0, 5.0])
}

fn feed(h: &mut Hypothalamus, v: u32, n: usize) -> Option<Stage> {
    (0..n).map(|_| h.push(Some(v))).last().unwrap()
}

#[test]
fn says_nothing_until_the_window_is_full() {
    let mut h = hypo();
    assert_eq!(feed(&mut h, 80, WINDOW - 1), None);
    assert_eq!(h.push(Some(80)), Some(Stage::Full));
}

#[test]
fn walks_down_the_stages_at_the_thresholds() {
    let mut h = hypo();
    assert_eq!(feed(&mut h, 71, WINDOW), Some(Stage::Full));
    assert_eq!(feed(&mut h, 70, WINDOW), Some(Stage::Hungry));
    assert_eq!(feed(&mut h, 60, WINDOW), Some(Stage::Starving));
    assert_eq!(feed(&mut h, 50, WINDOW), Some(Stage::Exhausted));
}

#[test]
fn low_readings_among_good_ones_are_not_hunger() {
    let mut h = hypo();
    feed(&mut h, 80, WINDOW);
    for _ in 0..50 {
        assert_eq!(feed(&mut h, 49, WINDOW - 1), Some(Stage::Full));
        assert_eq!(h.push(Some(80)), Some(Stage::Full));
    }
}

#[test]
fn a_rebounding_voltage_does_not_undo_hunger() {
    let mut h = hypo();
    feed(&mut h, 69, WINDOW);
    assert_eq!(feed(&mut h, 75, 3 * WINDOW), Some(Stage::Hungry));
}

#[test]
fn a_swapped_pack_starts_over_but_one_missed_read_does_not() {
    let mut h = hypo();
    feed(&mut h, 69, WINDOW);
    assert_eq!(h.push(None), Some(Stage::Hungry));
    h.push(Some(69));
    for _ in 0..6 {
        h.push(None);
    }
    assert_eq!(h.push(Some(80)), None);
    assert_eq!(feed(&mut h, 80, WINDOW), Some(Stage::Full));
}

#[test]
fn led_bytes_match_the_firmware_table() {
    let bytes = [
        None,
        Some(Stage::Full),
        Some(Stage::Hungry),
        Some(Stage::Starving),
    ]
    .map(|stage| led_byte(stage, RetreatPhase::Idle));
    assert_eq!(&bytes, b"0123");
}

#[test]
fn an_exhausted_arm_is_not_shown_asleep_while_it_can_still_move() {
    // On the way back to the rest pose, and for good if there is no rest pose to go to.
    for phase in [RetreatPhase::Idle, RetreatPhase::Returning] {
        assert_eq!(led_byte(Some(Stage::Exhausted), phase), b'3', "{phase:?}");
    }
}

#[test]
fn a_limp_arm_breathes_whatever_the_battery_says() {
    // Unplugged, then a charged pack: the arm stays limp until the daemon restarts, so the LED
    // must not say it is ready.
    for stage in [None, Some(Stage::Full), Some(Stage::Exhausted)] {
        assert_eq!(led_byte(stage, RetreatPhase::Limp), b'4', "{stage:?}");
    }
}

#[test]
fn thresholds_must_be_three_and_falling() {
    assert_eq!(parse_thresholds("7.0, 6.0,5.0"), Ok([7.0, 6.0, 5.0]));
    for bad in [
        "7.0,6.0",
        "6.0,7.0,5.0",
        "7,7,5",
        "7,6,x",
        "7,6,-1",
        "NaN,6,5",
    ] {
        assert!(parse_thresholds(bad).is_err(), "{bad}");
    }
}

// This arm's offsets (daemon log, 2026-12-24) and its rest pose as read limp that day.
const OFFSETS: [Option<f32>; 6] = [
    Some(1772.0),
    Some(-1299.0),
    Some(1408.0),
    Some(-1873.0),
    Some(1949.0),
    Some(1939.0),
];
const REST: [f32; ARM] = [3807.0, 3773.0, 288.0, 1046.0, 2971.0];
const TARGET: [f32; 6] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];

fn raw(corrected: f32, motor: usize) -> f32 {
    (corrected + OFFSETS[motor].unwrap()).rem_euclid(4096.0)
}

#[test]
fn idle_retreat_passes_the_client_through() {
    let mut r = Retreat::new(REST);
    let out = r.tick(5, false, true, TARGET, [0.0; 6], &OFFSETS);
    assert_eq!(out, (TARGET, RetreatPhase::Idle));
}

#[test]
fn retreat_goes_the_long_way_when_the_short_one_leads_through_the_stop() {
    // wrist_roll travels 105..3990 corrected and rests near 1022: from 3900 the short way round
    // the encoder is up through 4095/0, which the joint cannot do.
    let mut present = [REST[0], REST[1], REST[2], REST[3], raw(3900.0, 4), 0.0];
    let mut r = Retreat::new(REST);
    let mut last = 3900.0;
    for step in 0..100 {
        let (t, phase) = r.tick(
            step * RETREAT_NS / 100,
            true,
            true,
            TARGET,
            present,
            &OFFSETS,
        );
        assert_eq!(phase, RetreatPhase::Returning);
        let c = (t[4] - OFFSETS[4].unwrap()).rem_euclid(4096.0);
        assert!(c <= last + 0.5 && last - c < 40.0, "{last} -> {c}");
        assert!((1021.0..=3900.5).contains(&c), "{c}");
        assert!((t[0] - REST[0]).abs() < 0.5, "a joint already there stays");
        assert_eq!(t[5], TARGET[5], "the gripper stays with the client");
        last = c;
        present[4] = t[4];
    }
    assert!(last - 1022.0 < 40.0);
    let (_, phase) = r.tick(RETREAT_NS, true, true, TARGET, present, &OFFSETS);
    assert_eq!(phase, RetreatPhase::Limp);
    assert!(r.off_rest(&present)[4].abs() < 40.0);
}

#[test]
fn limp_is_final_even_with_a_fresh_pack() {
    let mut r = Retreat::new(REST);
    r.tick(0, true, true, TARGET, [0.0; 6], &OFFSETS);
    r.tick(RETREAT_NS, true, true, TARGET, [0.0; 6], &OFFSETS);
    let (_, phase) = r.tick(2 * RETREAT_NS, false, true, TARGET, [0.0; 6], &OFFSETS);
    assert_eq!(phase, RetreatPhase::Limp);
}

#[test]
fn losing_the_client_or_the_offsets_means_limp_at_once() {
    let mut r = Retreat::new(REST);
    r.tick(0, true, true, TARGET, [0.0; 6], &OFFSETS);
    let (_, phase) = r.tick(1, true, false, TARGET, [0.0; 6], &OFFSETS);
    assert_eq!(phase, RetreatPhase::Limp);

    let mut unknown = OFFSETS;
    unknown[2] = None;
    let mut r = Retreat::new(REST);
    let (_, phase) = r.tick(0, true, true, TARGET, [0.0; 6], &unknown);
    assert_eq!(phase, RetreatPhase::Limp);
}

#[test]
fn rest_pose_is_five_counts_on_the_circle() {
    assert_eq!(parse_rest_pose("3807, 3773,288,1046,2971"), Ok(REST));
    for bad in [
        "1,2,3,4",
        "1,2,3,4,4096",
        "1,2,3,4,-1",
        "1,2,3,4,x",
        "1,2,3,4,NaN",
    ] {
        assert!(parse_rest_pose(bad).is_err(), "{bad}");
    }
}

#[test]
fn the_led_shows_from_the_first_reading_without_settling_the_stage() {
    let mut h = hypo();
    assert_eq!(h.shown(), None);
    assert_eq!(
        h.push(Some(49)),
        None,
        "one low reading must not move the arm"
    );
    assert_eq!(h.shown(), Some(Stage::Exhausted));
    h.push(Some(80));
    assert_eq!(h.shown(), Some(Stage::Full), "and does not stick");
    assert_eq!(feed(&mut h, 80, WINDOW), Some(Stage::Full));
    assert_eq!(h.shown(), Some(Stage::Full));
}

#[test]
fn a_stop_on_the_way_back_starts_it_over_instead_of_letting_the_clock_run_out() {
    use so101_impedance_ctrl::hypothalamus::{Retreat, RetreatPhase};
    let mut r = Retreat::new([1000.0; 5]);
    let offsets = [Some(0.0); 6];
    let at = [2000.0; 6];
    let (_, phase) = r.tick(0, true, true, at, at, &offsets);
    assert_eq!(phase, RetreatPhase::Returning);
    r.interrupt();
    assert_eq!(r.phase(), RetreatPhase::Idle);
    // A minute later, let go: from where the arm is, not straight to limp.
    let (target, phase) = r.tick(60_000_000_000, true, true, at, at, &offsets);
    assert_eq!(phase, RetreatPhase::Returning);
    assert_eq!(target, at);
    // Limp is final; a stop does not bring the torque back.
    r.tick(70_000_000_000, true, true, at, at, &offsets);
    r.interrupt();
    assert_eq!(r.phase(), RetreatPhase::Limp);
}
