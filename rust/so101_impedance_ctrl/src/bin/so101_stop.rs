//! Stops the arm where it is, or lets it go again. For a person to run: nothing in this repository
//! may call it, because a stop that a program can lift is not a stop.
//!
//!     so101_stop            hold the arm where it is
//!     so101_stop --release  let it go: it moves again at the client's next command
//!
//! `SIGUSR1` kills a program that does not know it, and a daemon killed that way can leave the
//! servos driving at their last duty (daemon README, "Shutdown leaves the arm down"). So the kernel
//! is asked first whether the daemon has a handler, and nothing is sent to one that has not.

use std::process::ExitCode;
use std::time::{Duration, Instant};

use clap::Parser;
use so101_impedance_ctrl::shm;

const DAEMON: &str = "so101_impedance_ctrl";

#[derive(Parser)]
struct Cli {
    /// Let the arm go again.
    #[arg(long)]
    release: bool,
    /// The daemon's `--shm-name`, read to see whether it did stop.
    #[arg(long, default_value = "so101_impedance")]
    shm_name: String,
}

/// Whether `/proc/<pid>/status` says the process has a handler for `sig`.
fn catches(status: &str, sig: i32) -> bool {
    status
        .lines()
        .find_map(|l| l.strip_prefix("SigCgt:"))
        .and_then(|mask| u64::from_str_radix(mask.trim(), 16).ok())
        .is_some_and(|mask| mask & (1 << (sig - 1)) != 0)
}

/// Whether a NUL-separated `/proc/<pid>/cmdline` is the daemon's control loop.
fn is_daemon(cmdline: &str) -> bool {
    let mut args = cmdline.split('\0');
    args.next().and_then(|a| a.rsplit('/').next()) == Some(DAEMON)
        && !args.any(|a| a == "--release-only")
}

fn daemons() -> Vec<i32> {
    let Ok(proc) = std::fs::read_dir("/proc") else {
        return Vec::new();
    };
    proc.flatten()
        .filter_map(|e| e.file_name().to_str()?.parse().ok())
        .filter(|pid| {
            std::fs::read(format!("/proc/{pid}/cmdline"))
                .is_ok_and(|c| is_daemon(&String::from_utf8_lossy(&c)))
        })
        .collect()
}

/// `None` if the shared memory cannot be read.
fn fault_flags(shm_name: &str) -> Option<u32> {
    let shmem = shared_memory::ShmemConf::new()
        .os_id(shm_name)
        .open()
        .ok()?;
    if shmem.len() < std::mem::size_of::<shm::ShmLayout>() {
        return None;
    }
    // SAFETY: the segment is at least as large as the layout, page-aligned, and outlives the
    // reference; the fields are plain numbers and are read under the seqlock.
    let layout = unsafe { &*(shmem.as_ptr() as *const shm::ShmLayout) };
    if layout.layout_version != shm::LAYOUT_VERSION {
        return None;
    }
    shm::seqlock_read(
        &layout.output.seq,
        &layout.output.data,
        |o| o.fault_flags,
        8,
    )
}

fn main() -> ExitCode {
    let args = Cli::parse();
    let pids = daemons();
    if pids.is_empty() {
        eprintln!("no {DAEMON} is running: nothing to stop");
        return ExitCode::FAILURE;
    }
    let (sig, what) = if args.release {
        (libc::SIGUSR2, "release")
    } else {
        (libc::SIGUSR1, "stop")
    };
    let mut sent = false;
    for pid in pids {
        let status = std::fs::read_to_string(format!("/proc/{pid}/status")).unwrap_or_default();
        if !catches(&status, sig) {
            eprintln!(
                "NOT STOPPED: daemon {pid} does not know this signal and would die of it with the \
                 torque on. Nothing was sent. Support the arm and cut its power; then rebuild and \
                 restart the daemon."
            );
            continue;
        }
        // SAFETY: plain kill(2) on a process just checked to handle this signal.
        if unsafe { libc::kill(pid, sig) } != 0 {
            let e = std::io::Error::last_os_error();
            eprintln!("NOT SENT: {what} to daemon {pid}: {e}");
            continue;
        }
        println!("{what} sent to daemon {pid}");
        sent = true;
    }
    if !sent {
        return ExitCode::FAILURE;
    }
    if args.release {
        println!("the arm stays where it is until the client's next command");
        return ExitCode::SUCCESS;
    }
    let deadline = Instant::now() + Duration::from_secs(1);
    while Instant::now() < deadline {
        if fault_flags(&args.shm_name).is_some_and(|f| f & shm::FAULT_STOPPED != 0) {
            println!("stopped");
            return ExitCode::SUCCESS;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    eprintln!("NOT CONFIRMED: the daemon did not report the stop within 1 s");
    ExitCode::FAILURE
}

#[cfg(test)]
mod tests {
    use super::{catches, is_daemon};

    #[test]
    fn only_a_process_with_the_handler_is_signalled() {
        // 0x4a02 = signals 2, 10, 12, 15; the daemon before the stop caught 2 and 15 only.
        let new = "Name:\tx\nSigIgn:\t0000000000000000\nSigCgt:\t0000000000004a02\n";
        let old = "Name:\tx\nSigIgn:\t0000000000000a00\nSigCgt:\t0000000000004002\n";
        assert!(catches(new, libc::SIGUSR1) && catches(new, libc::SIGUSR2));
        assert!(!catches(old, libc::SIGUSR1) && !catches(old, libc::SIGUSR2));
        assert!(catches(old, libc::SIGTERM));
        assert!(!catches("", libc::SIGUSR1));
    }

    #[test]
    fn finds_the_loop_and_not_the_release_or_a_reader_of_its_log() {
        assert!(is_daemon("/x/so101_impedance_ctrl\0--port\0/dev/a\0"));
        assert!(!is_daemon("/x/so101_impedance_ctrl\0--release-only\0"));
        assert!(!is_daemon("less\0so101_impedance_ctrl\0"));
        assert!(!is_daemon("/x/so101_stop\0"));
    }
}
