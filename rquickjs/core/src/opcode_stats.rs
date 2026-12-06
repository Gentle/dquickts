//! Execution counts of the interpreter, for every runtime of the process: how often each
//! opcode ran, and how many calls of which kind there were. They are counted only with the
//! `opcode-stats` feature, which slows the interpreter down; without it, [`read`] returns `None`.

use alloc::vec::Vec;
use core::ffi::{c_char, c_int, CStr};

#[allow(non_snake_case)]
extern "C" {
    fn JS_GetOpcodeStats(opcodes: *mut u64, calls: *mut u64) -> c_int;
    fn JS_GetOpcodeName(op: c_int) -> *const c_char;
}

/// The kinds of calls counted, in the order of [`Stats::calls`].
pub const CALL_KINDS: [&str; 4] = ["call", "resume", "c_function", "get_property"];

/// Counts since the process started.
#[derive(Clone, Debug)]
pub struct Stats {
    /// By opcode: its name and how often it ran (opcodes that never ran included).
    pub opcodes: Vec<(&'static str, u64)>,
    /// By kind of call (see [`CALL_KINDS`]).
    pub calls: [u64; 4],
}

/// The counts so far, or `None` in a build without the `opcode-stats` feature.
pub fn read() -> Option<Stats> {
    let mut opcodes = [0u64; 256];
    let mut calls = [0u64; 4];
    if unsafe { JS_GetOpcodeStats(opcodes.as_mut_ptr(), calls.as_mut_ptr()) } == 0 {
        return None;
    }
    let opcodes = (0..256)
        .filter_map(|op| {
            let name = unsafe { JS_GetOpcodeName(op) };
            (!name.is_null()).then(|| {
                let name = unsafe { CStr::from_ptr(name) }.to_str().unwrap_or("?");
                (name, opcodes[op as usize])
            })
        })
        .collect();
    Some(Stats { opcodes, calls })
}

#[cfg(all(test, feature = "opcode-stats"))]
mod test {
    use crate::{Context, Runtime};

    #[test]
    fn counts_opcodes_and_calls() {
        let before = super::read().unwrap();
        let rt = Runtime::new().unwrap();
        let ctx = Context::full(&rt).unwrap();
        ctx.with(|ctx| {
            ctx.eval::<(), _>("let x = 0; for (let i = 0; i < 1000; i++) x = Math.max(x, i);")
                .unwrap();
        });
        let after = super::read().unwrap();
        let count = |s: &super::Stats, name: &str| {
            s.opcodes.iter().find(|(n, _)| *n == name).map_or(0, |(_, c)| *c)
        };
        assert_eq!(count(&after, "post_inc") - count(&before, "post_inc"), 1000);
        assert_eq!(count(&after, "call_method") - count(&before, "call_method"), 1000);
        assert!(after.calls[2] >= before.calls[2] + 1000);
    }
}
