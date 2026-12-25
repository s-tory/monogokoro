use so101_impedance_ctrl::shm::NUM_MOTORS;
use so101_impedance_ctrl::stop::{Drive, Stop, Tick, RESUME_NS};

const MS: u64 = 1_000_000;
const POSE: [f32; NUM_MOTORS] = [2000.0, 1500.0, 2500.0, 1000.0, 4090.0, 2100.0];
const TARGET: [f32; NUM_MOTORS] = [2300.0, 1400.0, 2600.0, 1100.0, 20.0, 2000.0];

/// A tick of a client that is alive and moving the arm.
fn live(now_ns: u64) -> Tick {
    Tick {
        now_ns,
        requested: false,
        driven: true,
        read_ok: true,
        reframed: false,
        input_ts: now_ns,
        target_pos: TARGET,
        k_gain: [1.5; NUM_MOTORS],
        d_gain: [0.04; NUM_MOTORS],
        present_pos: POSE,
    }
}

fn held(target_pos: [f32; NUM_MOTORS]) -> Drive {
    Drive::Hold {
        target_pos,
        k_gain: [1.5; NUM_MOTORS],
        d_gain: [0.04; NUM_MOTORS],
    }
}

/// Stopped at 1 s with a live client.
fn stopped() -> Stop {
    let mut s = Stop::new();
    let t = Tick {
        requested: true,
        ..live(1000 * MS)
    };
    assert_eq!(s.tick(&t), held(POSE));
    s
}

#[test]
fn nothing_changes_until_somebody_asks() {
    let mut s = Stop::new();
    assert_eq!(s.tick(&live(1000 * MS)), Drive::Client);
    let silent = Tick {
        driven: false,
        ..live(2000 * MS)
    };
    assert_eq!(s.tick(&silent), Drive::Client);
    assert!(!s.engaged());
}

#[test]
fn every_joint_including_the_gripper_is_pinned_where_it_was() {
    let mut s = stopped();
    // Pushed, retargeted and re-gained: the pin and the gains are still those of the stop.
    let t = Tick {
        requested: true,
        present_pos: [0.0; NUM_MOTORS],
        k_gain: [0.0; NUM_MOTORS],
        d_gain: [0.0; NUM_MOTORS],
        ..live(1500 * MS)
    };
    assert_eq!(s.tick(&t), held(POSE));
    assert!(s.engaged());
}

#[test]
fn it_outlives_the_client_and_never_runs_out() {
    let mut s = stopped();
    for hour in 1..=24 {
        let t = Tick {
            requested: true,
            driven: false,
            input_ts: 1000 * MS,
            ..live(hour * 3_600_000 * MS)
        };
        assert_eq!(s.tick(&t), held(POSE), "after {hour} h");
    }
}

#[test]
fn letting_go_moves_nothing_until_the_client_speaks_again() {
    let mut s = stopped();
    // The last thing the client wrote before it was let go is still lying there.
    for ms in [2000, 2100, 60_000] {
        let t = Tick {
            driven: false,
            input_ts: 1999 * MS,
            ..live(ms * MS)
        };
        assert_eq!(s.tick(&t), held(POSE), "at {ms} ms");
        assert!(s.engaged());
    }
}

#[test]
fn a_command_from_before_the_release_does_not_count_even_while_it_is_fresh() {
    let mut s = stopped();
    let t = Tick {
        input_ts: 1990 * MS,
        ..live(2000 * MS)
    };
    assert_eq!(s.tick(&t), held(POSE));
}

#[test]
fn the_arm_walks_to_the_client_instead_of_leaping() {
    let mut s = stopped();
    let t0 = 2000 * MS;
    // Same instant as the release: written before the daemon knew.
    assert_eq!(s.tick(&live(t0)), held(POSE));
    let start = t0 + 10 * MS;
    let mut last = POSE;
    let mut now = start;
    while now < start + RESUME_NS {
        let Drive::Resume { target_pos } = s.tick(&live(now)) else {
            panic!("not resuming at {now}");
        };
        for i in 0..NUM_MOTORS {
            let step = so101_impedance_ctrl::control::wrapped_delta(target_pos[i], last[i]).abs();
            // 300 counts in 3 s at 2.5 ms a tick is 0.25 a tick.
            assert!(step < 0.5, "joint {i} stepped {step}");
        }
        last = target_pos;
        now += 5 * MS / 2;
    }
    assert!(!s.engaged());
    assert_eq!(s.tick(&live(start + RESUME_NS)), Drive::Client);
    // wrist_roll crossed the encoder seam the short way, as the impedance law itself does.
    assert!(last[4] > 4090.0 || last[4] < 21.0, "{}", last[4]);
}

#[test]
fn a_client_that_dies_on_the_way_back_is_the_watchdogs_business() {
    let mut s = stopped();
    s.tick(&live(2000 * MS));
    assert!(matches!(s.tick(&live(2010 * MS)), Drive::Resume { .. }));
    let t = Tick {
        driven: false,
        input_ts: 2010 * MS,
        ..live(2200 * MS)
    };
    assert_eq!(s.tick(&t), Drive::Client);
}

#[test]
fn stopping_again_on_the_way_back_pins_the_new_place() {
    let mut s = stopped();
    s.tick(&live(2000 * MS));
    s.tick(&live(2010 * MS));
    let here = [1800.0; NUM_MOTORS];
    let t = Tick {
        requested: true,
        present_pos: here,
        ..live(3000 * MS)
    };
    assert_eq!(s.tick(&t), held(here));
}

#[test]
fn a_limp_arm_stays_limp_even_if_the_client_comes_back() {
    let mut s = Stop::new();
    let t = Tick {
        requested: true,
        driven: false,
        ..live(1000 * MS)
    };
    assert_eq!(s.tick(&t), Drive::Limp);
    let back = Tick {
        requested: true,
        ..live(2000 * MS)
    };
    assert_eq!(s.tick(&back), Drive::Limp);
    // Let go: limp until a new command, then from wherever the arm lies.
    assert_eq!(
        s.tick(&Tick {
            driven: false,
            input_ts: 2000 * MS,
            ..live(3000 * MS)
        }),
        Drive::Limp
    );
    let Drive::Resume { target_pos } = s.tick(&live(3010 * MS)) else {
        panic!("not resuming");
    };
    assert_eq!(target_pos, POSE);
}

#[test]
fn positions_that_changed_meaning_are_not_chased() {
    // A client connecting to a stopped arm rewrites the calibration, and every position jumps.
    let mut s = stopped();
    let elsewhere = [500.0; NUM_MOTORS];
    let mut t = Tick {
        requested: true,
        reframed: true,
        read_ok: false, // the slew gate doubts the first read in the new frame
        ..live(1100 * MS)
    };
    assert_eq!(s.tick(&t), Drive::Limp);
    t.reframed = false;
    t.read_ok = true;
    t.present_pos = elsewhere;
    assert_eq!(s.tick(&t), held(elsewhere));
}

#[test]
fn after_losing_sight_of_the_arm_it_holds_where_the_arm_is_found() {
    let mut s = stopped();
    s.lost_sight();
    let fallen = [900.0; NUM_MOTORS];
    let t = Tick {
        requested: true,
        present_pos: fallen,
        ..live(1200 * MS)
    };
    assert_eq!(s.tick(&t), held(fallen));
}
