// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! Session-snapshot primitive and an unconditional-restore RAII guard.
//!
//! The core [`RestoreOnDrop`] guard is always available (and unit-testable
//! without a model): it runs a closure on drop, no matter how the scope exits
//! — normal return, `?`, or panic — which is what makes a suspended `/btw`
//! aside safe (BTW-SUSPEND-DESIGN §4.2 step 3, §4.5: restore must run even on
//! the interrupt/error path).

/// Runs `restore` exactly once when dropped, unconditionally.
///
/// Use it to guarantee a captured session snapshot is reloaded on *every* exit
/// path from an aside — success, error, or interrupt. Dropping is the only way
/// it fires, so there is no "disarm": the aside path always wants the restore.
#[derive(Debug)]
pub struct RestoreOnDrop<F: FnMut()> {
    restore: Option<F>,
}

impl<F: FnMut()> RestoreOnDrop<F> {
    /// Wraps a restore action to run when the guard drops.
    pub fn new(restore: F) -> Self {
        Self {
            restore: Some(restore),
        }
    }
}

impl<F: FnMut()> Drop for RestoreOnDrop<F> {
    fn drop(&mut self) {
        if let Some(mut restore) = self.restore.take() {
            restore();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::RestoreOnDrop;
    use std::cell::Cell;

    #[test]
    fn guard_restores_on_normal_exit() {
        let restored = Cell::new(false);
        {
            let _g = RestoreOnDrop::new(|| restored.set(true));
        }
        assert!(restored.get(), "guard must restore when the scope ends");
    }

    // Restore must run even when the aside loop is interrupted (§4.2 step 3):
    // simulate an interrupt that returns early from the scope and assert the
    // guard still fired.
    #[test]
    fn aside_restores_on_interrupt() {
        let restored = Cell::new(false);
        let interrupted = |flag: bool| -> Option<()> {
            let _g = RestoreOnDrop::new(|| restored.set(true));
            if flag {
                // Aside was interrupted: bail out of the scope early.
                return None;
            }
            Some(())
        };
        assert_eq!(interrupted(true), None);
        assert!(
            restored.get(),
            "restore must run on the interrupt/early-return path"
        );
    }

    // The main task's state (transcript + KV, modeled here as a String) is
    // byte-identical before and after a suspended aside that mutated it.
    #[test]
    fn aside_leaves_transcript_untouched() {
        use std::cell::RefCell;
        let state = RefCell::new(String::from("[user]\nmain task\n"));
        let snapshot = state.borrow().clone();
        {
            let _g = RestoreOnDrop::new(|| *state.borrow_mut() = snapshot.clone());
            // Destructive aside overwrites the shared state.
            *state.borrow_mut() = String::from("[user]\nbtw question\n");
            assert_eq!(*state.borrow(), "[user]\nbtw question\n");
        }
        assert_eq!(
            *state.borrow(),
            "[user]\nmain task\n",
            "aside must leave the main transcript untouched"
        );
    }
}
