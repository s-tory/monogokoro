//! Library crate backing the `so101_impedance_ctrl` binary, split out so unit tests can exercise
//! the protocol/shared-memory/control-law logic without a real serial port or RT scheduler.

pub mod cerebellum;
pub mod control;
pub mod feetech;
/// The pontine relay. A sibling of `cerebellum`, not a part of it: the pontine nuclei sit in the
/// brainstem and relay cortex to the cerebellum, which is exactly this module's position in the
/// data flow -- between shared memory and the mossy fibres.
pub mod hypothalamus;
pub mod pontine;
pub mod rt;
pub mod shm;
/// The startle reflex, the second brainstem nucleus after `pontine`: an onset in the ears'
/// audio (`rust/cochlea`) pins the arm joints for a moment. Off unless `--startle-port` is given.
pub mod startle;
/// A stop that holds the arm until a person lets it go. Works without Python.
pub mod stop;
/// Smooths jumps in the commanded target; next to the cerebellum because losing the cerebellum is
/// what makes corrections jerky. See the module doc.
pub mod superpose;
