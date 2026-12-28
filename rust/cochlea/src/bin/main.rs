//! The ears (cochlea) v0, raw-audio mode: stream both ICS-43434 mics to the PC untouched.
//!
//! Written on 2026-12-10 as the raw mode of a Pacinian corpuscle (a fingertip slip sensor); the
//! mics have since moved to the wrist as ears (`README.md`). The only reader on the robot's side is
//! the daemon's startle reflex (`rust/so101_impedance_ctrl/src/startle.rs`); the magic stays
//! `PCv0` so the two keep matching.
//!
//! I2S master, Philips, 48 kHz, 2 slots x 32 bit (the ICS-43434 wants 64 SCK per WS frame and
//! sends 24-bit two's complement, MSB first). 48 kHz is in the mic's
//! high-performance mode (23-51.6 kHz per the datasheet). Until 2026-12-28 this ran at 16 kHz, its
//! low-power mode; going down to that later is a filter, going up is not possible.
//!
//! Pins (README.md circuit): BCLK = D1/GPIO3, WS (LRCL) = D2/GPIO4, SD (DOUT) = D3/GPIO5.
//!
//! Wire format over USB Serial/JTAG, little endian, one packet per `FRAMES` stereo frames:
//!
//! | bytes | field |
//! |---|---|
//! | 4 | magic `b"PCv0"` |
//! | 4 | `seq`, u32, +1 per packet |
//! | 2 | `dropped`, u16, DMA restarts so far (each one loses audio) |
//! | 2 | `frames`, u16 |
//! | 4 x frames | slot 0 then slot 1, each the top 16 bits of the 32-bit slot, i16 |
//!
//! Which slot is the mic with SEL tied low is NOT assumed here: the tap test decides it.
//!
//! The other direction carries the hunger LED (D10/GPIO10 -> 220 Ohm -> LED -> GND, lit on high):
//! two bytes, `b'L'` then a stage, repeated about once a second by the daemon
//! (`rust/so101_impedance_ctrl/src/hypothalamus/`).
//!
//! | stage | LED |
//! |---|---|
//! | `b'0'` | off |
//! | `b'1'` | on (full) |
//! | `b'2'` | 1.5 s on, 1.5 s off (hungry) |
//! | `b'3'` | 0.3 s on, 0.3 s off (starving) |
//! | `b'4'` | breathing, a breath every 2.5 s (limp, waiting for a person) |
//!
//! With no command for `LED_TIMEOUT_TICKS` the LED goes dark by itself, so a lit LED means a live
//! daemon. That, and the blinking, run in a timer interrupt and not in the main loop: `usb.write`
//! waits forever once the host stops reading, which is exactly the case the timeout is for.
#![no_std]
#![no_main]
#![deny(
    clippy::mem_forget,
    reason = "mem::forget is generally not safe to do with esp_hal types, especially those \
    holding buffers for the duration of a data transfer."
)]
#![deny(clippy::large_stack_frames)]

use core::cell::RefCell;
use core::sync::atomic::{AtomicU8, AtomicU32, Ordering};

use critical_section::Mutex;
use esp_backtrace as _;
use esp_hal::Blocking;
use esp_hal::clock::CpuClock;
use esp_hal::dma_rx_stream_buffer;
use esp_hal::gpio::{DriveMode, NoPin};
use esp_hal::handler;
use esp_hal::i2s::master::{Channels, DataFormat, I2s, TdmConfig};
use esp_hal::ledc::channel::{self, Channel, ChannelHW, ChannelIFace};
use esp_hal::ledc::timer::{self, TimerIFace};
use esp_hal::ledc::{LSGlobalClkSource, Ledc, LowSpeed};
use esp_hal::main;
use esp_hal::time::{Duration, Rate};
use esp_hal::timer::PeriodicTimer;
use esp_hal::timer::timg::TimerGroup;
use esp_hal::usb::usb_serial_jtag::UsbSerialJtag;

esp_bootloader_esp_idf::esp_app_desc!();

const SAMPLE_RATE_HZ: u32 = 48_000;
/// Stereo frames per USB packet: 384 frames = 8 ms at 48 kHz. 8 ms is what the startle reflex
/// takes a peak over, so it stays put when the rate changes.
const FRAMES: usize = 384;
/// One stereo frame in the DMA buffer: two 32-bit slots.
const FRAME_BYTES: usize = 8;
const HEADER_BYTES: usize = 12;
const PACKET_BYTES: usize = HEADER_BYTES + FRAMES * 4;

const LED_TICK_MS: u32 = 20;
/// 3 s: the daemon sends once a second, so this rides over two missed commands.
const LED_TIMEOUT_TICKS: u32 = 3000 / LED_TICK_MS;
/// Half periods: 1.5 s when hungry, 0.3 s when starving, by eye (tory, 2026-12-24).
const SLOW_HALF_TICKS: u32 = 1500 / LED_TICK_MS;
const FAST_HALF_TICKS: u32 = 300 / LED_TICK_MS;
/// One breath: in, out, rest; 24 a minute. A child's, because this arm has not reached the age of
/// awareness yet (tory, 2026-12-25): asleep, 1-2 year olds breathe 24-40 times a minute and 3-5
/// year olds 22-34 (Sleep Foundation). In : the rest of the cycle is 2 : 3, about what sleeping
/// adults do; how the 3 splits into out and rest is a choice, not a source.
const BREATH_IN_TICKS: u32 = 1000 / LED_TICK_MS;
const BREATH_OUT_TICKS: u32 = 900 / LED_TICK_MS;
const BREATH_REST_TICKS: u32 = 600 / LED_TICK_MS;

/// Above the 24 kHz that 48 kHz sampling can carry: the LED sits on the ears' board.
const LED_PWM_HZ: u32 = 25_000;
/// Full on, in the units of `Duty11Bit`.
const LED_ON: u32 = 1 << 11;
/// The top of a breath. 30% could not be seen by day (tory, 2026-12-25).
const BREATH_PEAK: u32 = LED_ON;

/// Last commanded stage, and ticks since it arrived. Plain loads and stores only: this core has no
/// atomic read-modify-write, and the main loop cannot interrupt the handler.
static STAGE: AtomicU8 = AtomicU8::new(b'0');
static TICKS_SINCE_COMMAND: AtomicU32 = AtomicU32::new(0);
static LED_TIMER: Mutex<RefCell<Option<PeriodicTimer<'static, Blocking>>>> =
    Mutex::new(RefCell::new(None));

/// Brightness `phase` ticks into a breath. Squared, because the eye is far more sensitive to steps
/// near dark: a straight ramp looks like it jumps on and then hardly changes.
fn breath(phase: u32) -> u32 {
    let t = phase % (BREATH_IN_TICKS + BREATH_OUT_TICKS + BREATH_REST_TICKS);
    let (level, of) = if t < BREATH_IN_TICKS {
        (t, BREATH_IN_TICKS)
    } else {
        let out = t - BREATH_IN_TICKS;
        (BREATH_OUT_TICKS.saturating_sub(out), BREATH_OUT_TICKS)
    };
    BREATH_PEAK * level * level / (of * of)
}

#[handler]
fn led_tick() {
    static PHASE: AtomicU32 = AtomicU32::new(0);
    static SHOWN: AtomicU8 = AtomicU8::new(b'0');
    static DUTY: AtomicU32 = AtomicU32::new(0);

    let age = TICKS_SINCE_COMMAND
        .load(Ordering::Relaxed)
        .saturating_add(1);
    TICKS_SINCE_COMMAND.store(age, Ordering::Relaxed);
    let stage = if age <= LED_TIMEOUT_TICKS {
        STAGE.load(Ordering::Relaxed)
    } else {
        b'0'
    };
    // A new stage starts its pattern from the top.
    let phase = if stage == SHOWN.load(Ordering::Relaxed) {
        PHASE.load(Ordering::Relaxed).wrapping_add(1)
    } else {
        0
    };
    SHOWN.store(stage, Ordering::Relaxed);
    PHASE.store(phase, Ordering::Relaxed);

    let blink = |half: u32| {
        if (phase / half).is_multiple_of(2) {
            LED_ON
        } else {
            0
        }
    };
    let duty = match stage {
        b'1' => LED_ON,
        b'2' => blink(SLOW_HALF_TICKS),
        b'3' => blink(FAST_HALF_TICKS),
        b'4' => breath(phase),
        _ => 0,
    };
    if duty != DUTY.load(Ordering::Relaxed) {
        DUTY.store(duty, Ordering::Relaxed);
        // The channel `main` configured cannot be shared with an interrupt (it is not `Send`).
        // Setting a duty only needs the channel's number, so a pinless handle to it will do.
        Channel::<LowSpeed>::new(channel::Number::Channel0, NoPin).set_duty_hw(duty);
    }
    critical_section::with(|cs| {
        if let Some(timer) = LED_TIMER.borrow_ref_mut(cs).as_mut() {
            timer.clear_interrupt();
        }
    });
}

/// Take whatever the host sent. `after_l` carries a command split across two calls.
fn read_led_commands(usb: &mut UsbSerialJtag<'static, Blocking>, after_l: &mut bool) {
    while let Ok(byte) = usb.read_byte() {
        if *after_l && (b'0'..=b'4').contains(&byte) {
            STAGE.store(byte, Ordering::Relaxed);
            TICKS_SINCE_COMMAND.store(0, Ordering::Relaxed);
        }
        *after_l = byte == b'L';
    }
}

#[allow(
    clippy::large_stack_frames,
    reason = "the packet and DMA staging buffers live in main for the program's whole life"
)]
#[main]
fn main() -> ! {
    let config = esp_hal::Config::default().with_cpu_clock(CpuClock::max());
    let peripherals = esp_hal::init(config);

    let mut usb = UsbSerialJtag::new(peripherals.USB_DEVICE);

    let mut ledc = Ledc::new(peripherals.LEDC);
    ledc.set_global_slow_clock(LSGlobalClkSource::APBClk);
    let mut pwm = ledc.timer::<LowSpeed>(timer::Number::Timer0);
    pwm.configure(timer::config::Config {
        duty: timer::config::Duty::Duty11Bit,
        clock_source: timer::LSClockSource::APBClk,
        frequency: Rate::from_hz(LED_PWM_HZ),
    })
    .unwrap();
    let mut led = ledc.channel(channel::Number::Channel0, peripherals.GPIO10);
    led.configure(channel::config::Config {
        timer: &pwm,
        duty_pct: 0,
        drive_mode: DriveMode::PushPull,
    })
    .unwrap();

    let mut led_timer = PeriodicTimer::new(TimerGroup::new(peripherals.TIMG0).timer0);
    led_timer.set_interrupt_handler(led_tick);
    led_timer.listen();
    led_timer
        .start(Duration::from_millis(LED_TICK_MS.into()))
        .unwrap();
    critical_section::with(|cs| LED_TIMER.borrow_ref_mut(cs).replace(led_timer));
    let mut after_l = false;

    let i2s = I2s::new(
        peripherals.I2S0,
        peripherals.DMA_CH0,
        TdmConfig::new_tdm_philips()
            .with_sample_rate(Rate::from_hz(SAMPLE_RATE_HZ))
            .with_data_format(DataFormat::Data32Channel32)
            .with_channels(Channels::STEREO),
    )
    .unwrap();

    let mut rx = i2s
        .i2s_rx
        .with_bclk(peripherals.GPIO3)
        .with_ws(peripherals.GPIO4)
        .with_din(peripherals.GPIO5)
        .build();

    // 48 KiB = 128 ms of audio at 384 kB/s: room for the host to stall briefly. The chunk (one
    // DMA descriptor) must be a whole number of 8-byte frames: with 1023 one descriptor's worth of
    // samples per buffer lap (both channels at once) came out as a constant 0x00FF,
    // which on 2026-12-10 looked like a broadband 8-35 Hz room rumble until the counts were read.
    let mut buffer = dma_rx_stream_buffer!(48 * 1024, 1024);

    let mut raw = [0u8; FRAMES * FRAME_BYTES];
    let mut packet = [0u8; PACKET_BYTES];
    packet[0..4].copy_from_slice(b"PCv0");
    let mut seq: u32 = 0;
    let mut dropped: u16 = 0;
    let mut filled: usize = 0;

    loop {
        let mut transfer = match rx.read(buffer) {
            Ok(t) => t,
            Err((_, r, b)) => {
                rx = r;
                buffer = b;
                dropped = dropped.wrapping_add(1);
                continue;
            }
        };

        // Stream until the DMA runs out of free descriptors (the host stopped reading long
        // enough to fill the buffer), then restart and count it.
        while !transfer.is_done() {
            let want = (raw.len() - filled).min(transfer.available_bytes());
            let want = want - want % FRAME_BYTES;
            if want == 0 {
                continue;
            }
            filled += transfer.pop(&mut raw[filled..filled + want]);
            if filled < raw.len() {
                continue;
            }
            filled = 0;

            packet[4..8].copy_from_slice(&seq.to_le_bytes());
            packet[8..10].copy_from_slice(&dropped.to_le_bytes());
            packet[10..12].copy_from_slice(&(FRAMES as u16).to_le_bytes());
            for (i, frame) in raw.as_chunks::<FRAME_BYTES>().0.iter().enumerate() {
                // A 32-bit slot is little endian in memory; its top 16 bits are bytes 2..4.
                let o = HEADER_BYTES + i * 4;
                packet[o..o + 2].copy_from_slice(&frame[2..4]);
                packet[o + 2..o + 4].copy_from_slice(&frame[6..8]);
            }
            let _ = usb.write(&packet);
            read_led_commands(&mut usb, &mut after_l);
            seq = seq.wrapping_add(1);
        }

        let (r, b) = transfer.stop();
        rx = r;
        buffer = b;
        dropped = dropped.wrapping_add(1);
        filled = 0;
    }
}
