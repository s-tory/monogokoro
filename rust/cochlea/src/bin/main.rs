//! The ears (cochlea) v0, raw-audio mode: stream both ICS-43434 mics to the PC untouched.
//!
//! Written on 2026-12-10 as the raw mode of a Pacinian corpuscle (a fingertip slip sensor), and
//! unchanged since the mics moved to the wrist as ears (`README.md`). The only reader on the PC
//! is the daemon's startle reflex (`rust/so101_impedance_ctrl/src/startle.rs`); the magic stays
//! `PCv0` so the two keep matching.
//!
//! I2S master, Philips, 16 kHz, 2 slots x 32 bit (the ICS-43434 wants 64 SCK per WS frame and
//! sends 24-bit two's complement, MSB first). 16 kHz is the mic's low-power mode
//! (6.25-18.75 kHz per the datasheet); high-performance mode starts at 23 kHz.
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
//! The other direction carries the hunger LED (D10/GPIO10 -> 1 kOhm -> LED -> GND, lit on high):
//! two bytes, `b'L'` then a stage, repeated about once a second by the daemon
//! (`rust/so101_impedance_ctrl/src/hypothalamus.rs`).
//!
//! | stage | LED |
//! |---|---|
//! | `b'0'` | off |
//! | `b'1'` | on (full) |
//! | `b'2'` | 1.5 s on, 1.5 s off (hungry) |
//! | `b'3'` | 0.3 s on, 0.3 s off (starving) |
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
use esp_hal::gpio::{Level, Output, OutputConfig};
use esp_hal::handler;
use esp_hal::i2s::master::{Channels, DataFormat, I2s, TdmConfig};
use esp_hal::main;
use esp_hal::time::{Duration, Rate};
use esp_hal::timer::PeriodicTimer;
use esp_hal::timer::timg::TimerGroup;
use esp_hal::usb::usb_serial_jtag::UsbSerialJtag;

esp_bootloader_esp_idf::esp_app_desc!();

const SAMPLE_RATE_HZ: u32 = 16_000;
/// Stereo frames per USB packet: 128 frames = 8 ms at 16 kHz.
const FRAMES: usize = 128;
/// One stereo frame in the DMA buffer: two 32-bit slots.
const FRAME_BYTES: usize = 8;
const HEADER_BYTES: usize = 12;
const PACKET_BYTES: usize = HEADER_BYTES + FRAMES * 4;

const LED_TICK_MS: u64 = 50;
/// 3 s: the daemon sends once a second, so this rides over two missed commands.
const LED_TIMEOUT_TICKS: u32 = 60;
/// Half periods: 1.5 s when hungry, 0.3 s when starving, by eye (tory, 2026-12-24).
const SLOW_HALF_TICKS: u32 = 30;
const FAST_HALF_TICKS: u32 = 6;

/// Last commanded stage, and ticks since it arrived. Plain loads and stores only: this core has no
/// atomic read-modify-write, and the main loop cannot interrupt the handler.
static STAGE: AtomicU8 = AtomicU8::new(b'0');
static TICKS_SINCE_COMMAND: AtomicU32 = AtomicU32::new(0);
type LedAndTimer = (Output<'static>, PeriodicTimer<'static, Blocking>);
static LED: Mutex<RefCell<Option<LedAndTimer>>> = Mutex::new(RefCell::new(None));

#[handler]
fn led_tick() {
    static PHASE: AtomicU32 = AtomicU32::new(0);
    let phase = PHASE.load(Ordering::Relaxed).wrapping_add(1);
    PHASE.store(phase, Ordering::Relaxed);
    let age = TICKS_SINCE_COMMAND
        .load(Ordering::Relaxed)
        .saturating_add(1);
    TICKS_SINCE_COMMAND.store(age, Ordering::Relaxed);

    let on = age <= LED_TIMEOUT_TICKS
        && match STAGE.load(Ordering::Relaxed) {
            b'1' => true,
            b'2' => (phase / SLOW_HALF_TICKS).is_multiple_of(2),
            b'3' => (phase / FAST_HALF_TICKS).is_multiple_of(2),
            _ => false,
        };
    critical_section::with(|cs| {
        if let Some((led, timer)) = LED.borrow_ref_mut(cs).as_mut() {
            timer.clear_interrupt();
            led.set_level(if on { Level::High } else { Level::Low });
        }
    });
}

/// Take whatever the host sent. `after_l` carries a command split across two calls.
fn read_led_commands(usb: &mut UsbSerialJtag<'static, Blocking>, after_l: &mut bool) {
    while let Ok(byte) = usb.read_byte() {
        if *after_l && (b'0'..=b'3').contains(&byte) {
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

    let led = Output::new(peripherals.GPIO10, Level::Low, OutputConfig::default());
    let mut timer = PeriodicTimer::new(TimerGroup::new(peripherals.TIMG0).timer0);
    timer.set_interrupt_handler(led_tick);
    timer.listen();
    timer.start(Duration::from_millis(LED_TICK_MS)).unwrap();
    critical_section::with(|cs| LED.borrow_ref_mut(cs).replace((led, timer)));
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

    // 16 KiB = 128 ms of audio at 128 KiB/s: room for the host to stall briefly. The chunk (one
    // DMA descriptor) must be a whole number of 8-byte frames: with 1023 one descriptor's worth of
    // samples per buffer lap (every 128 ms, both channels at once) came out as a constant 0x00FF,
    // which on 2026-12-10 looked like a broadband 8-35 Hz room rumble until the counts were read.
    let mut buffer = dma_rx_stream_buffer!(16 * 1024, 1024);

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
