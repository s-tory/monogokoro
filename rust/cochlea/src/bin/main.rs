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
#![no_std]
#![no_main]
#![deny(
    clippy::mem_forget,
    reason = "mem::forget is generally not safe to do with esp_hal types, especially those \
    holding buffers for the duration of a data transfer."
)]
#![deny(clippy::large_stack_frames)]

use esp_backtrace as _;
use esp_hal::clock::CpuClock;
use esp_hal::dma_rx_stream_buffer;
use esp_hal::i2s::master::{Channels, DataFormat, I2s, TdmConfig};
use esp_hal::main;
use esp_hal::time::Rate;
use esp_hal::usb::usb_serial_jtag::UsbSerialJtag;

esp_bootloader_esp_idf::esp_app_desc!();

const SAMPLE_RATE_HZ: u32 = 16_000;
/// Stereo frames per USB packet: 128 frames = 8 ms at 16 kHz.
const FRAMES: usize = 128;
/// One stereo frame in the DMA buffer: two 32-bit slots.
const FRAME_BYTES: usize = 8;
const HEADER_BYTES: usize = 12;
const PACKET_BYTES: usize = HEADER_BYTES + FRAMES * 4;

#[allow(
    clippy::large_stack_frames,
    reason = "the packet and DMA staging buffers live in main for the program's whole life"
)]
#[main]
fn main() -> ! {
    let config = esp_hal::Config::default().with_cpu_clock(CpuClock::max());
    let peripherals = esp_hal::init(config);

    let mut usb = UsbSerialJtag::new(peripherals.USB_DEVICE);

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
            seq = seq.wrapping_add(1);
        }

        let (r, b) = transfer.stop();
        rx = r;
        buffer = b;
        dropped = dropped.wrapping_add(1);
        filled = 0;
    }
}
