use so101_impedance_ctrl::shm::NUM_MOTORS;
use so101_impedance_ctrl::startle::{
    levels, Freeze, OnsetDetector, PacketParser, Shared, GRIPPER, SILENCE_DBFS,
};

/// A packet laid out the way `rust/cochlea/src/bin/main.rs` writes one.
fn packet(seq: u32, dropped: u16, frames: &[[i16; 2]]) -> Vec<u8> {
    let mut p = Vec::new();
    p.extend_from_slice(b"PCv0");
    p.extend_from_slice(&seq.to_le_bytes());
    p.extend_from_slice(&dropped.to_le_bytes());
    p.extend_from_slice(&(frames.len() as u16).to_le_bytes());
    for f in frames {
        p.extend_from_slice(&f[0].to_le_bytes());
        p.extend_from_slice(&f[1].to_le_bytes());
    }
    p
}

#[test]
fn packets_survive_being_split_anywhere_and_garbage_in_front() {
    let frames: Vec<[i16; 2]> = (0..128).map(|i| [i as i16, -(i as i16)]).collect();
    let mut stream = vec![0x55, b'P', b'C', 0x00, 0xAA];
    stream.extend(packet(7, 1, &frames));
    stream.extend(packet(8, 1, &frames));
    for split in 0..stream.len() {
        let mut parser = PacketParser::new();
        let mut got = parser.feed(&stream[..split]);
        got.extend(parser.feed(&stream[split..]));
        assert_eq!(got.len(), 2, "split at {split}");
        assert_eq!((got[0].seq, got[1].seq), (7, 8));
        assert_eq!(got[0].dropped, 1);
        assert_eq!(got[1].frames, frames);
    }
}

#[test]
fn a_magic_with_an_impossible_frame_count_is_skipped_not_waited_on() {
    let mut stream = b"PCv0\x00\x00\x00\x00\x00\x00\xff\xff".to_vec(); // 65535 frames
    stream.extend(packet(1, 0, &[[1, 2]]));
    let got = PacketParser::new().feed(&stream);
    assert_eq!(got.len(), 1);
    assert_eq!(got[0].seq, 1);
}

#[test]
fn a_dc_offset_alone_is_silence_and_full_scale_is_zero_dbfs() {
    let dc = vec![[1000i16, -500]; 128];
    let lv = levels(&dc);
    assert_eq!(lv[0].peak_dbfs, SILENCE_DBFS);
    assert_eq!(lv[1].rms_dbfs, SILENCE_DBFS);

    // A square wave between -32767 and +32767: mean 0, |x| = 32767 everywhere.
    let sq: Vec<[i16; 2]> = (0..128)
        .map(|i| if i % 2 == 0 { [32767, 0] } else { [-32767, 0] })
        .collect();
    let lv = levels(&sq);
    assert!(lv[0].peak_dbfs.abs() < 0.01, "{}", lv[0].peak_dbfs);
    assert!(lv[0].rms_dbfs.abs() < 0.01, "{}", lv[0].rms_dbfs);
    assert_eq!(lv[1].peak_dbfs, SILENCE_DBFS);
}

#[test]
fn only_the_upward_crossing_on_the_chosen_slot_is_an_onset() {
    let loud = levels(
        &(0..128)
            .map(|i| [0, if i % 2 == 0 { 30000 } else { -30000 }])
            .collect::<Vec<_>>(),
    );
    let quiet = levels(
        &(0..128)
            .map(|i| [if i % 2 == 0 { 30000 } else { -30000 }, (i % 3) as i16])
            .collect::<Vec<_>>(),
    );
    let mut d = OnsetDetector::new(-6.0, 1, None);
    assert!(
        !d.push(&quiet),
        "slot 0 is loud, but the detector reads slot 1"
    );
    assert!(d.push(&loud));
    assert!(!d.push(&loud), "a sound that stays loud is one onset");
    assert!(!d.push(&quiet));
    assert!(d.push(&loud));
}

fn alternating(a: i16, b: i16) -> Vec<[i16; 2]> {
    (0..128)
        .map(|i| if i % 2 == 0 { [a, b] } else { [-a, -b] })
        .collect()
}

#[test]
fn with_a_margin_a_touch_is_not_an_onset_and_a_clap_is() {
    // A clap: servo side loud, fingertip 20 dB down. A touch: both loud, fingertip louder.
    let clap = levels(&alternating(3000, 30000));
    let touch = levels(&alternating(30000, 20000));
    let quiet = levels(&alternating(10, 10));

    let mut d = OnsetDetector::new(-10.0, 1, Some(6.0));
    assert!(
        !d.push(&touch),
        "slot 1 is past the threshold but below slot 0"
    );
    assert!(!d.push(&quiet));
    assert!(d.push(&clap));

    // Without the margin the touch is an onset: the condition the margin was added to remove.
    let mut d = OnsetDetector::new(-10.0, 1, None);
    assert!(d.push(&touch));
}

#[test]
fn the_summary_pairs_come_from_the_same_packet() {
    let s = Shared::new();
    let touch = levels(&alternating(30000, 20000)); // loudest on slot 0
    let clap = levels(&alternating(3000, 30000)); // loudest on slot 1
    let other = levels(&alternating(1000, 25000)); // louder slot 1 than the touch, quieter than the clap
    s.record(&touch);
    s.record(&clap);
    s.record(&other);
    let [l0, l1] = s.take_loudest();
    assert_eq!(l0, [touch[0].peak_dbfs, touch[1].peak_dbfs]);
    assert_eq!(l1, [clap[0].peak_dbfs, clap[1].peak_dbfs]);
    assert_eq!(s.take_loudest(), [[SILENCE_DBFS; 2]; 2], "taking resets");
}

const MS: u64 = 1_000_000;

fn targets(v: f32) -> [f32; NUM_MOTORS] {
    [v; NUM_MOTORS]
}

#[test]
fn an_onset_pins_the_arm_where_it_is_and_leaves_the_gripper_to_the_policy() {
    let mut f = Freeze::new(300, 1000, 0);
    let (out, held) = f.tick(0, 0, true, targets(2000.0), targets(1500.0));
    assert!(!held);
    assert_eq!(out, targets(2000.0));

    let (out, held) = f.tick(MS, 1, true, targets(2000.0), targets(1510.0));
    assert!(held);
    for (i, &v) in out.iter().enumerate() {
        assert_eq!(v, if i == GRIPPER { 2000.0 } else { 1510.0 }, "motor {i}");
    }

    // Still pinned to where it was at onset, not to where it is now.
    let (out, held) = f.tick(200 * MS, 1, true, targets(2100.0), targets(1600.0));
    assert!(held);
    assert_eq!(out[0], 1510.0);
    assert_eq!(out[GRIPPER], 2100.0);

    assert_eq!(f.fired, 1);
}

#[test]
fn after_the_freeze_the_arm_is_led_back_to_a_moving_target_without_a_step() {
    let mut f = Freeze::new(300, 1000, 0);
    f.tick(0, 1, true, targets(1000.0), targets(1000.0));
    // The leader ran 500 counts ahead during the freeze. No step at the moment the pin lets go.
    let (out, held) = f.tick(300 * MS, 1, true, targets(1500.0), targets(1010.0));
    assert!(held, "the way back is still the reflex's");
    assert_eq!((out[0], out[GRIPPER]), (1000.0, 1500.0));
    // Half way there after half of RESUME_NS, measured to where the target is now.
    let (out, held) = f.tick(1800 * MS, 1, true, targets(1700.0), targets(1200.0));
    assert!(held);
    assert_eq!((out[0], out[GRIPPER]), (1350.0, 1700.0));
    // No tick on the way asks for more than its share.
    let mut last = 1350.0;
    for ms in 1801..3300 {
        let (out, _) = f.tick(ms * MS, 1, true, targets(1700.0), targets(1200.0));
        assert!((out[0] - last).abs() < 0.5, "{ms} ms: {last} -> {}", out[0]);
        last = out[0];
    }
    let (out, held) = f.tick(3300 * MS, 1, true, targets(1700.0), targets(1690.0));
    assert!(!held);
    assert_eq!(out, targets(1700.0));
}

#[test]
fn a_sound_on_the_way_back_freezes_the_arm_where_it_has_got_to() {
    let mut f = Freeze::new(300, 1000, 0);
    f.tick(0, 1, true, targets(1000.0), targets(1000.0));
    f.tick(300 * MS, 1, true, targets(1500.0), targets(1000.0));
    // 1.2 s after the pin let go: past the refractory period, still on the way.
    let (out, held) = f.tick(1500 * MS, 2, true, targets(1500.0), targets(1190.0));
    assert!(held);
    assert_eq!((f.fired, out[0]), (2, 1190.0));
}

#[test]
fn an_unsafe_tick_on_the_way_back_ends_it() {
    let mut f = Freeze::new(300, 1000, 0);
    f.tick(0, 1, true, targets(1000.0), targets(1000.0));
    f.tick(300 * MS, 1, true, targets(1500.0), targets(1000.0));
    f.tick(400 * MS, 1, false, targets(1500.0), targets(1000.0));
    let (out, held) = f.tick(500 * MS, 1, true, targets(1500.0), targets(900.0));
    assert!(!held);
    assert_eq!(out, targets(1500.0));
}

#[test]
fn onsets_during_a_freeze_or_its_refractory_period_are_counted_not_obeyed() {
    let mut f = Freeze::new(300, 1000, 0);
    f.tick(0, 1, true, targets(0.0), targets(0.0));
    f.tick(100 * MS, 2, true, targets(0.0), targets(0.0)); // during the freeze
    f.tick(300 * MS, 2, true, targets(0.0), targets(0.0)); // freeze ends here
    f.tick(800 * MS, 3, true, targets(0.0), targets(0.0)); // refractory
    assert_eq!((f.fired, f.suppressed), (1, 2));
    let (_, held) = f.tick(1301 * MS, 4, true, targets(0.0), targets(0.0));
    assert!(held, "refractory is over 1000 ms after the freeze ended");
    assert_eq!((f.fired, f.suppressed), (2, 2));
}

#[test]
fn onsets_from_before_the_loop_started_do_not_fire() {
    let mut f = Freeze::new(300, 1000, 5);
    let (_, held) = f.tick(0, 5, true, targets(0.0), targets(0.0));
    assert!(!held);
}

#[test]
fn an_unsafe_tick_cancels_a_freeze_and_swallows_its_onset() {
    let mut f = Freeze::new(300, 0, 0);
    let (_, held) = f.tick(0, 1, true, targets(0.0), targets(0.0));
    assert!(held);
    let (out, held) = f.tick(MS, 1, false, targets(7.0), targets(0.0));
    assert!(!held);
    assert_eq!(out, targets(7.0));
    let (_, held) = f.tick(2 * MS, 2, false, targets(7.0), targets(0.0));
    assert!(!held, "an onset on an unsafe tick does not fire");
    let (_, held) = f.tick(3 * MS, 2, true, targets(7.0), targets(0.0));
    assert!(!held, "and does not fire later either");
}

#[test]
fn a_finished_freeze_reports_how_far_the_arm_drifted_and_the_policy_ran_ahead() {
    let mut f = Freeze::new(300, 1000, 0);
    f.tick(0, 1, true, targets(1000.0), targets(1000.0));
    let mut present = targets(1000.0);
    present[1] = 1004.0;
    present[GRIPPER] = 1500.0; // the gripper is not pinned, so it does not count
    let mut target = targets(1000.0);
    target[2] = 1030.0;
    f.tick(100 * MS, 1, true, target, present);
    assert_eq!(f.take_finished(), None, "still frozen");
    f.tick(301 * MS, 1, true, target, targets(1000.0));
    let r = f.take_finished().expect("ended");
    assert_eq!((r.ticks, r.max_drift, r.policy_lead), (2, 4.0, 30.0));
    assert_eq!(f.take_finished(), None, "reported once");
}
